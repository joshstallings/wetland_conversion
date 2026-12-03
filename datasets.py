"""
Datasets, batch samplers and the DataModule for the array pipeline. Everything
reads from data/arrays through arrays.py; nothing here touches the source
parquet.

"""

import json
import time
from pathlib import Path

import numpy as np
import pytorch_lightning as pl
import torch
from torch.utils.data import DataLoader, get_worker_info

import arrays as array_io


def dist_norm_stats(arrays, is_train):
    """
    Mean and std of dist_to_developed_2019_m over this fold's train rows.

    Train rows only, always, and the same numbers get reused for val. Computing it
    from val too would leak val's distribution into the model's input scale. This
    is also why the array artifact stores dist in raw meters: normalization stats
    are a fold dependent quantity, so baking them into the file would freeze one
    fold's answer into an artifact shared by all five.

    Replaces the streaming path's filtered parquet scan with two reductions over
    one 237 MB array. Rows that are not finite are excluded and the count is
    printed rather than silently dropped, which is what the old per batch version
    did. build_arrays.py measured zero of them across the whole array, so this
    warning should never fire.
    """
    dist = arrays["dist"]
    finite = np.isfinite(dist)
    n_bad = int(np.sum(is_train & ~finite))
    if n_bad:
        print(f"WARNING: {n_bad:,} train rows have a dist that is not finite, excluded from mean/std")

    mask = is_train & finite
    n = int(mask.sum())
    if n < 2:
        raise ValueError(f"only {n} finite train rows for the dist normalization stats")

    mean = float(np.mean(dist, where=mask, dtype=np.float64))
    std = float(np.std(dist, where=mask, dtype=np.float64))
    if std == 0:
        std = 1.0  # guard a constant column against divide by zero
    return np.float32(mean), np.float32(std)


class GatherDataset:
    """
    Random access rows by index array. __getitem__ takes a whole batch of row
    indices, not one index.

    Returns (emb float16 (B, 192), dist float32 (B,), label float32 (B,)).
    """

    def __init__(self, arrays, dist_mean, dist_std):
        self.emb = arrays["emb"]
        self.dist = arrays["dist"]
        self.label = arrays["label"]
        self.dist_mean = np.float32(dist_mean)
        self.dist_std = np.float32(dist_std)

    def __len__(self):
        return self.emb.shape[0]

    def __getitem__(self, idx):
        emb = self.emb[idx]
        dist = (self.dist[idx] - self.dist_mean) / self.dist_std
        y = self.label[idx].astype(np.float32)
        return torch.from_numpy(emb), torch.from_numpy(dist), torch.from_numpy(y)


class SpanDataset:
    """
    Sequential reads over (start, stop) row spans, for validation and for scoring.
    One item is one span, already batch sized.

    Validation gets its own class because it reads slices rather than gathering.
    The array is block contiguous, so a fold's val rows are a few hundred
    contiguous spans, and a slice of the memmap is one sequential read instead of
    8,192 scattered ones. arrays.build_fold_index chops the spans into chunks.

    np.array() rather than a bare slice because np.load(mmap_mode="r") hands back
    a read only array.
    """

    def __init__(self, arrays, chunks, dist_mean, dist_std):
        self.emb = arrays["emb"]
        self.dist = arrays["dist"]
        self.label = arrays["label"]
        self.chunks = np.asarray(chunks, dtype=np.int64).reshape(-1, 2)
        self.dist_mean = np.float32(dist_mean)
        self.dist_std = np.float32(dist_std)

    def __len__(self):
        return len(self.chunks)

    @property
    def n_rows(self):
        return int((self.chunks[:, 1] - self.chunks[:, 0]).sum())

    def __getitem__(self, i):
        start, stop = self.chunks[i]
        emb = np.array(self.emb[start:stop])
        dist = (self.dist[start:stop] - self.dist_mean) / self.dist_std
        y = self.label[start:stop].astype(np.float32)
        return torch.from_numpy(emb), torch.from_numpy(dist), torch.from_numpy(y)


class StratifiedBatchSampler:
    """
    Composes every batch with a fixed positive to negative ratio, drawing from
    this fold's train rows. Yields int32 index arrays, one per batch.

    Positives are drawn without replacement within an epoch and reshuffled if
    steps_per_epoch asks for more than one pass. Negatives are drawn with
    replacement: at 1,984 per batch out of 47M, the expected number of duplicates
    in a batch is 0.04, and permuting a 47M element array every epoch to avoid
    that is not worth it.
    """

    def __init__(self, train_pos, train_neg, batch_size=2048, 
                 pos_per_batch=64,steps_per_epoch=None, hard_neg_frac=0.0, seed=0):
        if not 0 < pos_per_batch < batch_size:
            raise ValueError(f"pos_per_batch {pos_per_batch} must be in (0, {batch_size})")
        self.train_pos = train_pos
        self.train_neg = train_neg
        self.batch_size = batch_size
        self.pos_per_batch = pos_per_batch
        self.neg_per_batch = batch_size - pos_per_batch

        self.hard_neg_frac = float(hard_neg_frac)
        self.hard_neg = None

        self.seed = seed
        self.steps_per_epoch = (
            steps_per_epoch if steps_per_epoch is not None
            else max(train_pos.size // pos_per_batch, 1)
        )
        self._epoch = 0

    def set_hard_pool(self, hard_neg):
        """
        Swaps in the row indices that the miner ranked highest. Set 
        to None to go back to all uniform negatives. 
        """
        self.hard_neg = None if hard_neg is None else np.asarray(hard_neg, dtype=np.int32)

    @property
    def hard_per_batch(self):
        if self.hard_neg is None or self.hard_neg.size == 0:
            return 0

        return int(round(self.hard_neg_frac * self.neg_per_batch))

    @property
    def batch_pos_weight(self):
        """Residual negative to positive ratio still present in a batch after
        stratifying. Not wired into the loss by default, since focal loss is doing
        that job, but it is the right value if you ever pass one."""
        return self.neg_per_batch / self.pos_per_batch

    @property
    def batch_positive_rate(self):
        return self.pos_per_batch / self.batch_size

    def __len__(self):
        return self.steps_per_epoch

    def __iter__(self):
        # Seeded off (seed, epoch) so every epoch draws differently and the whole
        # run still reproduces from SEED alone. Lightning calls __iter__ once per
        # epoch, which is what makes the counter safe.
        rng = np.random.default_rng([self.seed, self._epoch])
        self._epoch += 1

        n_hard = self.hard_per_batch
        n_uniform = self.neg_per_batch - n_hard

        pos_order = rng.permutation(self.train_pos.size)
        cursor = 0
        for _ in range(self.steps_per_epoch):
            # If we have gone through all positives, reshuffle them
            if cursor + self.pos_per_batch > pos_order.size:
                pos_order = rng.permutation(self.train_pos.size)
                cursor = 0
            pos = self.train_pos[pos_order[cursor:cursor + self.pos_per_batch]]
            cursor += self.pos_per_batch

            # Get the uniform negatives then the hard negatives.
            neg = self.train_neg[rng.integers(0, self.train_neg.size, n_uniform)]
            if n_hard:
                hard = self.hard_neg[rng.integers(0, self.hard_neg.size, n_hard)]
                neg = np.concat([neg, hard])

            batch = np.concatenate([pos, neg])
            rng.shuffle(batch)
            yield batch


class SequentialIndexSampler:
    """
    Walks a fixed row index array in order, batch_size at a time. For scoring a
    fitted model over a chosen set of rows, not for training.
    """

    def __init__(self, row_idx, batch_size):
        self.row_idx = np.asarray(row_idx, dtype=np.int32)
        self.batch_size = batch_size

    def __len__(self):
        return (self.row_idx.size + self.batch_size - 1) // self.batch_size

    def __iter__(self):
        for start in range(0, self.row_idx.size, self.batch_size):
            yield self.row_idx[start:start + self.batch_size]


def _populate_worker(worker_id):
    info = get_worker_info()
    emb = getattr(info.dataset, "emb", None)
    if emb is not None and isinstance(emb, np.memmap):
        emb.reshape(-1).view(np.uint8)[::array_io.PAGE_BYTES].sum()


class ArrayDataModule(pl.LightningDataModule):
    """
    One fold's loaders over the array artifact.
    """

    def __init__(self, arrays, manifest, fold_code, fold_idx, batch_size=2048,
                 pos_per_batch=64, steps_per_epoch=None, val_batch_rows=8192,
                 train_eval_stride=10, hard_neg_frac=0.0, num_workers=0, seed=0):
        super().__init__()
        self.arrays = arrays
        self.manifest = manifest
        self.fold_code = fold_code
        self.fold_idx = fold_idx
        self.batch_size = batch_size
        self.pos_per_batch = pos_per_batch
        self.steps_per_epoch = steps_per_epoch
        self.val_batch_rows = val_batch_rows
        self.train_eval_stride = train_eval_stride
        self.hard_neg_frac = hard_neg_frac
        self.num_workers = num_workers
        self.seed = seed

    def setup(self, stage=None):
        # Everything is built for every stage at once, so this is guarded rather
        # than rebuilt per stage: train.py calls setup() itself to read
        # batch_pos_weight before constructing the model, and Trainer.fit would
        # otherwise redo the 0.7 second index build immediately afterwards.
        if getattr(self, "index", None) is not None:
            return

        self.index = array_io.build_fold_index(
            self.arrays, self.manifest, self.fold_code, self.fold_idx,
            val_chunk_rows=self.val_batch_rows,
        )
        self.dist_mean, self.dist_std = dist_norm_stats(self.arrays, self.index.is_train)

        self.gather_ds = GatherDataset(self.arrays, self.dist_mean, self.dist_std)
        self.val_ds = SpanDataset(
            self.arrays, self.index.val_chunks, self.dist_mean, self.dist_std
        )
        self.train_sampler = StratifiedBatchSampler(
            self.index.train_pos, self.index.train_neg,
            batch_size=self.batch_size, pos_per_batch=self.pos_per_batch,
            steps_per_epoch=self.steps_per_epoch, hard_neg_frac=self.hard_neg_frac, seed=self.seed + self.fold_idx,
        )

        # Scoring the fitted model on its own training blocks needs the natural
        # 0.28% rate, or the train AUPRC is not comparable to val. A strided
        # subsample of the train rows keeps that rate in expectation and cuts 47M
        # rows to 4.7M. Strided rather than random because the rows are block
        # ordered, so a stride stays spatially uniform and reads mostly sequentially.
        train_rows = np.flatnonzero(self.index.is_train).astype(np.int32)
        self.train_eval_idx = train_rows[::self.train_eval_stride]

    @property
    def batch_pos_weight(self):
        """See StratifiedBatchSampler.batch_pos_weight. Unused unless
        train.POS_WEIGHT is set."""
        return self.train_sampler.batch_pos_weight

    def sample_negative_candidates(self, n_candidates, rng):
        """
        Get N random negative indices. 
        """
        pool = self.index.train_neg
        n = min(n_candidates, pool.size)
        take = rng.choice(int(pool.size), size=int(n), replace=False)
        
        return np.sort(pool[take]).astype(np.int32)

    def _loader(self, dataset, sampler):
        return DataLoader(
            dataset,
            batch_size=None,  # disables automatic batching: the sampler yields whole batches
            sampler=sampler,
            num_workers=self.num_workers,
            worker_init_fn=_populate_worker if self.num_workers else None,
            persistent_workers=bool(self.num_workers),
        )

    def train_dataloader(self):
        return self._loader(self.gather_ds, self.train_sampler)

    def val_dataloader(self):
        # No sampler: SpanDataset items are already batches, in array order, so the
        # default sequential pass over them is exactly the sweep we want.
        return DataLoader(self.val_ds, batch_size=None, num_workers=0)

    def train_eval_dataloader(self):
        """Natural rate single pass over a subsample of the train rows, for scoring
        the fitted model on its own training data. Deliberately not
        train_dataloader(): those batches are stratified to 1:31, so precision and
        recall off them are not comparable to anything measured on val."""
        return self._loader(
            self.gather_ds, SequentialIndexSampler(self.train_eval_idx, self.val_batch_rows)
        )

    def mining_dataloader(self, rows, batch_rows=None):
        """
        Sequential scoring pass over chosen rows. This loader is built then
        thrown away once per mining round. 
        """
        sampler = SequentialIndexSampler(rows, batch_rows or self.val_batch_rows)
        return DataLoader(self.gather_ds, batch_size=None, sampler=sampler)


CELL_DIR = "data/cells_2019_2024_300m"
CELL_SCALARS = ("log1p_dist_mean", "log1p_dist_min", "n_wetland")


def load_cells(cell_dir=CELL_DIR):
    """
    Reads a build_cells.py output into RAM. Returns (cells, manifest).

    Everything is loaded resident, not mmapped. At 300 m the two embedding arrays
    are 0.9 GB each; at 90 m they are 6.6 GB each, which still fits on this
    machine but is the size to watch if cells get smaller.
    """
    cell_dir = Path(cell_dir)
    with open(cell_dir / "manifest.json") as fh:
        manifest = json.load(fh)
    names = ("emb_mean", "emb_std", "target", "n_wetland", "n_developed",
             "dist_mean", "dist_min", "block_code", "footprint_px", "area_converted")
    cells = {k: np.load(cell_dir / f"{k}.npy") for k in names}

    n = manifest["stats"]["n_cells"]
    for k, a in cells.items():
        if a.shape[0] != n:
            raise ValueError(f"{k}.npy has {a.shape[0]:,} rows, manifest says {n:,}")
    return cells, manifest


class CellDataset:
    """
    Random access cells by index array, same batch at a time convention as
    GatherDataset. Returns (emb_mean (B, 192), emb_std (B, 192), scalars (B, 3),
    target (B,), n_wetland (B,)), all float32 except n_wetland, which stays int32
    so the model can choose whether to weight by it.

    target_key and weight_key pick which cell arrays fill the last two slots. The
    weight should be the denominator of the target, so target times weight is a
    pixel count: n_wetland for the share, footprint_px for area_converted.
    """

    def __init__(self, cells, scalars, target_key="target", weight_key="n_wetland"):
        self.emb_mean = cells["emb_mean"]
        self.emb_std = cells["emb_std"]
        self.target = cells[target_key]
        self.n_wetland = cells[weight_key]
        self.scalars = scalars

    def __len__(self):
        return self.target.shape[0]

    def __getitem__(self, idx):
        return (torch.from_numpy(self.emb_mean[idx]), torch.from_numpy(self.emb_std[idx]),
                torch.from_numpy(self.scalars[idx]), torch.from_numpy(self.target[idx]),
                torch.from_numpy(self.n_wetland[idx]))


class ShuffledIndexSampler:
    """
    One pass over row_idx per epoch in a fresh order, batch_size at a time.
    Seeded off (seed, epoch) like StratifiedBatchSampler so a run reproduces from
    its seed. No stratification: about 3% of 300 m cells have any conversion, so a
    1,024 cell batch carries about 30 positives at the natural rate already.
    """

    def __init__(self, row_idx, batch_size, seed=0):
        self.row_idx = np.asarray(row_idx, dtype=np.int64)
        self.batch_size = batch_size
        self.seed = seed
        self._epoch = 0

    def __len__(self):
        return (self.row_idx.size + self.batch_size - 1) // self.batch_size

    def __iter__(self):
        rng = np.random.default_rng([self.seed, self._epoch])
        self._epoch += 1
        order = self.row_idx[rng.permutation(self.row_idx.size)]
        for start in range(0, order.size, self.batch_size):
            # Sorted within the batch so the fancy index walks memory forward.
            yield np.sort(order[start:start + self.batch_size])


class CellDataModule(pl.LightningDataModule):
    """
    One fold's loaders over a cell artifact from build_cells.py.

    fold_code is the same per block array ArrayDataModule takes
    (arrays.fold_of_code), so cell folds are the pixel folds: a cell inherits the
    fold of the 10 km block it sits in, and build_cells.py never lets a cell cross
    a block edge.

    min_wetland_train drops tiny cells from training only. Val always keeps every
    cell in the fold, so val numbers describe the real population and do not move
    when this knob does.

    pos_per_batch None trains on one shuffled pass over the train cells at their
    natural rate. An int switches to StratifiedBatchSampler with "positive" meaning
    any conversion in the cell. That is for the stage one classifier only: on the
    regressor it would inflate the share it learns to predict.

    positive_only keeps only cells with any conversion, in train and in val, for
    the stage two regressor on log share. val_all_idx and val_all_dataloader still
    cover every val cell, so stage two can be scored on the cells stage one sees.

    target_key and weight_key go straight to CellDataset. Folds, filters and
    scalars do not depend on them.
    """

    def __init__(self, cells, manifest, fold_code, fold_idx, batch_size=1024,
                 val_batch_size=8192, min_wetland_train=1, pos_per_batch=None,
                 steps_per_epoch=None, num_workers=0, seed=0, positive_only=False,
                 target_key="target", weight_key="n_wetland"):
        super().__init__()
        self.cells = cells
        self.manifest = manifest
        self.fold_code = np.asarray(fold_code)
        self.fold_idx = fold_idx
        self.batch_size = batch_size
        self.val_batch_size = val_batch_size
        self.min_wetland_train = min_wetland_train
        self.pos_per_batch = pos_per_batch
        self.steps_per_epoch = steps_per_epoch
        self.num_workers = num_workers
        self.seed = seed
        self.positive_only = positive_only
        self.target_key = target_key
        self.weight_key = weight_key

    def setup(self, stage=None):
        if getattr(self, "train_idx", None) is not None:
            return

        c = self.cells
        if len(self.fold_code) != len(self.manifest["block_ids"]):
            raise ValueError("fold_code length does not match the cell manifest's block list")
        cell_fold = self.fold_code[c["block_code"]]
        is_train = cell_fold != self.fold_idx
        keep = c["n_developed"] > 0 if self.positive_only else np.ones(cell_fold.size, dtype=bool)
        self.train_idx = np.flatnonzero(is_train & keep & (c["n_wetland"] >= self.min_wetland_train))
        self.val_idx = np.flatnonzero(~is_train & keep)
        self.val_all_idx = np.flatnonzero(~is_train)

        if np.any(cell_fold[self.train_idx] == self.fold_idx):
            raise AssertionError("train cells include val fold cells, the fold mask was dropped")
        if self.train_idx.size == 0 or self.val_idx.size == 0:
            raise AssertionError(f"fold {self.fold_idx} has an empty train or val split")

        # The distances go through log1p before the z score. They run 30 m to
        # 110 km, but conversion all but stops past 1.5 km (0.01% of 300 m cells
        # with any conversion), so on raw meters the long tail sets the std and the
        # 30 to 1,500 m range that carries the signal lands in a sliver near the
        # bottom. n_wetland is z scored on its raw count. It's bounded (1 to 100 at
        # 300 m, 1 to 1,089 at 990 m) with no long tail to tame. Stats from the
        # train cells only, same rule as dist_norm_stats.
        raw = np.stack([np.log1p(c["dist_mean"]), np.log1p(c["dist_min"]), c["n_wetland"]],
                       axis=1).astype(np.float64)
        mu = raw[self.train_idx].mean(axis=0)
        sd = raw[self.train_idx].std(axis=0)
        sd[sd == 0] = 1.0
        self.scalar_mean, self.scalar_std = mu.astype(np.float32), sd.astype(np.float32)
        scalars = ((raw - mu) / sd).astype(np.float32)

        self.ds = CellDataset(c, scalars, self.target_key, self.weight_key)
        if self.positive_only and self.pos_per_batch is not None:
            raise ValueError("pos_per_batch stratifies on any conversion, which positive_only already fixes at 100%")
        if self.pos_per_batch is None:
            if self.steps_per_epoch is not None:
                raise ValueError("steps_per_epoch only applies with pos_per_batch set")
            self.train_sampler = ShuffledIndexSampler(self.train_idx, self.batch_size,
                                                      seed=self.seed + self.fold_idx)
        else:
            is_pos = c["n_developed"][self.train_idx] > 0
            self.train_sampler = StratifiedBatchSampler(
                self.train_idx[is_pos], self.train_idx[~is_pos],
                batch_size=self.batch_size, pos_per_batch=self.pos_per_batch,
                steps_per_epoch=self.steps_per_epoch, seed=self.seed + self.fold_idx,
            )
        self.log_split()

    @property
    def batch_positive_rate(self):
        """Share of train batch cells with any conversion, which is the fold's own
        rate unless pos_per_batch is set."""
        if isinstance(self.train_sampler, StratifiedBatchSampler):
            return self.train_sampler.batch_positive_rate
        return float((self.cells["n_developed"][self.train_idx] > 0).mean())

    def log_split(self):
        """Cell counts and positive rates for this fold, so a val metric always has
        the rate it was computed against sitting next to it."""
        c = self.cells
        print(f"fold {self.fold_idx}  {self.manifest['cell_size_m']} m cells  "
              f"min_wetland_train {self.min_wetland_train}")
        for name, idx in (("train", self.train_idx), ("val", self.val_idx)):
            n_dev, n_wet = int(c["n_developed"][idx].sum()), int(c["n_wetland"][idx].sum())
            print(f"  {name:>5}  cells {idx.size:>10,}  any conversion {(c['n_developed'][idx] > 0).mean():.2%}  "
                  f"mean target {c['target'][idx].mean():.3%}  pixel rate {n_dev / n_wet:.3%}")

    def _loader(self, sampler):
        return DataLoader(self.ds, batch_size=None, sampler=sampler, num_workers=self.num_workers,
                          persistent_workers=bool(self.num_workers))

    def train_dataloader(self):
        return self._loader(self.train_sampler)

    def val_dataloader(self):
        return self._loader(SequentialIndexSampler(self.val_idx, self.val_batch_size))

    def val_all_dataloader(self):
        """Every val cell, converted or not, in val_all_idx order. Same as
        val_dataloader unless positive_only is set."""
        return self._loader(SequentialIndexSampler(self.val_all_idx, self.val_batch_size))

    def train_eval_dataloader(self):
        """Every train cell once, in order, for scoring the fitted model on its own
        training data with the same metrics as val."""
        return self._loader(SequentialIndexSampler(self.train_idx, self.val_batch_size))


def load_cell_pixels(cell_dir, cell_manifest):
    """
    Every wetland pixel of the source arrays, grouped by the cell it falls in, for
    models.CellVisionTransformerClassifier. Returns a dict of

        emb      (n_rows, 192) float16, the source emb.npy fully resident, in
                 source row order
        pix_idx  (n_rows,) int64, source rows in cell order: cell k's pixels are
                 pix_idx[ptr[k]:ptr[k + 1]]
        pos      (n_rows,) int32, in cell order, each pixel's slot in its cell's
                 image, row * cell_size_px + col from the cell's top left corner
        log_dist (n_rows,) float32, in cell order, log1p meters to 2019 developed
        ptr      (n_cells + 1,) int64 offsets from n_wetland
        img_px   cell_size_px, the image edge in pixels

    The pixel to cell mapping is rebuilt here with the same build_cells.py grid
    functions that made the cells rather than read from a saved index, then
    checked against the cell artifact: per cell pixel counts against n_wetland
    and every pixel inside its cell's footprint from cell_rowcol. A mismatch
    means the cells and arrays on disk are out of step, and it fails here instead
    of scattering pixels into the wrong image.

    emb is read whole into RAM, 22.8 GB at 2019 to 2024, so a batch gathers its
    pixels with one fancy index instead of page faulting through a memmap.
    """
    import build_cells

    cell_dir = Path(cell_dir)
    array_dir = Path(cell_manifest["source_array_dir"])
    with open(array_dir / "manifest.json") as fh:
        src = json.load(fh)
    if src["built_utc"] != cell_manifest["source_manifest"]["built_utc"]:
        raise AssertionError(
            f"{cell_dir} was built from arrays dated {cell_manifest['source_manifest']['built_utc']}, "
            f"{array_dir} on disk is dated {src['built_utc']}. Rerun build_cells.py."
        )

    t0 = time.time()
    n = cell_manifest["cell_size_px"]
    rowcol = np.load(array_dir / "rowcol.npy")
    block_code = np.load(array_dir / "block_code.npy")
    xy = np.load(array_dir / "xy.npy")
    brow, bcol = build_cells.block_grid(src)
    x_off, y_off = build_cells.pixel_grid_affine(xy, rowcol)
    col0, col1, row0, row1, _ = build_cells.block_pixel_ranges(xy, block_code, brow, bcol, x_off, y_off)
    del xy, block_code
    ncx = -(-(col1 - col0) // n)

    cell_rowcol = np.load(cell_dir / "cell_rowcol.npy").astype(np.int64)
    n_wetland = np.load(cell_dir / "n_wetland.npy")
    ptr = np.concatenate([[0], np.cumsum(n_wetland, dtype=np.int64)])
    n_rows = int(ptr[-1])
    if n_rows != src["total_rows"]:
        raise AssertionError("cell n_wetland does not add up to the source row count")

    pix_idx = np.empty(n_rows, dtype=np.int64)
    pos = np.empty(n_rows, dtype=np.int32)
    starts, counts = array_io.block_spans(src)
    cell_off = 0
    for code, (s, c) in enumerate(zip(starts, counts)):
        rc = rowcol[s:s + c]
        # Same key and same sort as build_cells.py, so cells come out in the order
        # it wrote them.
        key = build_cells.cell_keys(rc, code, n, col0, row0, ncx)
        order = np.argsort(key, kind="stable")
        cnt = np.unique(key[order], return_counts=True)[1]
        m = cnt.size
        if ptr[cell_off] != s or not np.array_equal(cnt, n_wetland[cell_off:cell_off + m]):
            raise AssertionError(f"block {code}: pixel counts per cell do not match n_wetland")
        cell_of = np.repeat(np.arange(cell_off, cell_off + m), cnt)
        r = rc[order, 0].astype(np.int64) - cell_rowcol[cell_of, 0]
        cc = rc[order, 1].astype(np.int64) - cell_rowcol[cell_of, 1]
        if r.min() < 0 or r.max() >= n or cc.min() < 0 or cc.max() >= n:
            raise AssertionError(f"block {code}: pixels fall outside their cell's footprint")
        pix_idx[s:s + c] = s + order
        pos[s:s + c] = r * n + cc
        cell_off += m
    if cell_off != n_wetland.size:
        raise AssertionError(f"mapped {cell_off:,} cells, the artifact has {n_wetland.size:,}")
    del rowcol
    print(f"pixel to cell index: {n_rows:,} pixels in {cell_off:,} cells, {time.time() - t0:.0f}s")

    # log1p for the same reason the cell scalars get it: the signal is in the 30
    # to 1,500 m range and the raw tail out to 110 km would set the std.
    log_dist = np.log1p(np.load(array_dir / "dist.npy")[pix_idx]).astype(np.float32)

    t0 = time.time()
    emb = np.load(array_dir / "emb.npy")
    print(f"emb resident: {emb.nbytes / 1e9:.1f} GB in {time.time() - t0:.0f}s")
    return {"emb": emb, "pix_idx": pix_idx, "pos": pos, "log_dist": log_dist, "ptr": ptr,
            "img_px": n}


class CellImageDataset:
    """
    Cells as images of their 30 m pixels, a batch of cell indices at a time.

    Returns packed pixels, not a dense image: emb (N, 192) float16, dist (N,)
    float32, slot (N,) int64, then scalars (B, 3), target (B,), n_wetland (B,) as
    in CellDataset. slot is b * img_px**2 + pos, the pixel's place in a flat
    (B * img_px**2) image buffer, so the model fills the image with one scatter on
    device. Packed because a 300 m cell holds a median of 44 wetland pixels out of
    100 positions, so most of a dense image would be zeros shipped to the GPU.
    """

    def __init__(self, cells, pixels, scalars, dist_feat):
        self.emb = pixels["emb"]
        self.pix_idx = pixels["pix_idx"]
        self.pos = pixels["pos"]
        self.ptr = pixels["ptr"]
        self.n_px = pixels["img_px"] ** 2
        self.dist_feat = dist_feat
        self.scalars = scalars
        self.target = cells["target"]
        self.n_wetland = cells["n_wetland"]

    def __len__(self):
        return self.target.shape[0]

    def __getitem__(self, idx):
        idx = np.asarray(idx, dtype=np.int64)
        lengths = self.n_wetland[idx].astype(np.int64)
        first = np.cumsum(lengths) - lengths
        rows = np.repeat(self.ptr[idx], lengths) + np.arange(lengths.sum()) - np.repeat(first, lengths)
        slot = np.repeat(np.arange(idx.size, dtype=np.int64), lengths) * self.n_px + self.pos[rows]
        return (torch.from_numpy(self.emb[self.pix_idx[rows]]), torch.from_numpy(self.dist_feat[rows]),
                torch.from_numpy(slot), torch.from_numpy(self.scalars[idx]),
                torch.from_numpy(self.target[idx]), torch.from_numpy(self.n_wetland[idx]))


class CellImageDataModule(CellDataModule):
    """
    CellDataModule with cells served as pixel images. Folds, min_wetland_train,
    the cell scalars and the samplers all come from the parent unchanged, so val
    cells and their order match the mean and std classifier exactly and the two
    runs' val_preds join on cell_idx.

    The per pixel dist feature is log1p meters z scored over the pixels of this
    fold's train cells only, same rule as everywhere else.
    """

    def __init__(self, cells, manifest, pixels, fold_code, fold_idx, **kwargs):
        super().__init__(cells, manifest, fold_code, fold_idx, **kwargs)
        self.pixels = pixels

    def setup(self, stage=None):
        if isinstance(getattr(self, "ds", None), CellImageDataset):
            return
        super().setup(stage)

        in_train = np.zeros(self.cells["n_wetland"].size, dtype=bool)
        in_train[self.train_idx] = True
        pix_train = np.repeat(in_train, self.cells["n_wetland"])
        log_dist = self.pixels["log_dist"]
        mu = float(np.mean(log_dist, where=pix_train, dtype=np.float64))
        sd = float(np.std(log_dist, where=pix_train, dtype=np.float64)) or 1.0
        self.dist_mean, self.dist_std = np.float32(mu), np.float32(sd)
        dist_feat = ((log_dist - self.dist_mean) / self.dist_std).astype(np.float32)

        # The parent's CellDataset already holds the z scored cell scalars.
        self.ds = CellImageDataset(self.cells, self.pixels, self.ds.scalars, dist_feat)
