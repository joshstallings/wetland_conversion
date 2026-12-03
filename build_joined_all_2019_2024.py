"""
Joins every Florida pixel that is not open water in 2019 to its 2017, 2018 and
2019 AlphaEarth embeddings, one parquet per 60 km tile. The all pixel
counterpart of alphaearth_wetland_joined_2019_2024, built so the two line up:

    python build_labels.py 2024 --all-classes
    python build_joined_all_2019_2024.py

Embeddings are the uint8 tifs decoded as (byte - 128) / 127. That is the
encoding the original export used (SCALE_FACTOR 127, OFFSET 128 in the deleted
scripts/export_alphaearth_30m.py), and it reproduces the wetland parquet to the
bit. The rebuilt GEE/export_alphaearth_30m.py says 127.5, which does not match
these tifs.

block_id is the original 10 km rule on the NLCD CONUS origin, so a block id here
is the same square as in the wetland artifact. Tiles are 6 by 6 blocks exactly,
so no block spans two files, which build_arrays.py needs.

Pixels with no AlphaEarth coverage in any of the three years are dropped and
counted, as the original join did. The original export clipped to the exact
Florida polygon, so expect some of these along the coast and the state line,
where the NLCD pixel center test and the GEE clip disagree.

Every tile's wetland rows (label 0, 1, 2) are compared against the wetland
parquet for the same tile: same pixels, labels, distances, block ids and
embeddings, exactly. Any difference stops the build.

Writes /mnt/disks/data/alphaearth_all_joined_2019_2024/
"""

import argparse
import time
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import rasterio

from features import DIST_COL, N_EMBEDDING_DIMS, YEARS_2017_2019, emb_cols
from label_utils import CONTEXT_LABEL

LABELS_PATH = Path("data/sample_labels_all_2019_2024.parquet")
AE_DIR = Path("/mnt/disks/data/alphaearth_embeddings")
WETLAND_DIR = Path("/mnt/disks/data/alphaearth_wetland_joined_2019_2024")
DEST_DIR = Path("/mnt/disks/data/alphaearth_all_joined_2019_2024")

# NLCD CONUS upper left, which anchors both the 60 km tile grid and the 10 km
# block grid. The label table's row, col are relative to build_labels.py's
# window, whose origin sits at this many pixels in.
X0, Y0 = -2415585, 3314805
WINDOW_OFFSETS = (77955, 106578)  # build_labels.EXPECTED_WINDOW_OFFSETS
PIXEL_M = 30
TILE_PX = 2000
BLOCK_M = 10_000

EMB_OFFSET = 128.0
EMB_SCALE = 127.0
NODATA = 0

YEARS = YEARS_2017_2019
EMB_COLS = emb_cols(YEARS)
LABEL_COLS = ["row", "col", "x", "y", DIST_COL, "label", "lc_2019", "lc_2024"]

LABEL_NAMES = [
    "Remained wetland",
    "Converted to developed",
    "Converted to other (not developed)",
    "Not wetland in base year (context)",
]
assert len(LABEL_NAMES) == CONTEXT_LABEL + 1

# Rows per parquet row group. A full tile is 4M pixels, and at 192 float32
# columns that is 3 GB before arrow makes its own copy.
CHUNK = 1_000_000


def decode(codes):
    return (codes.astype(np.float32) - EMB_OFFSET) / EMB_SCALE


def block_ids(x, y):
    """Same float64 floor as the original join. Pixel centers sit 15 m off the
    30 m grid, so none can land exactly on a 10 km line."""
    br = np.floor((Y0 - y.astype(np.float64)) / BLOCK_M).astype(np.int32)
    bc = np.floor((x.astype(np.float64) - X0) / BLOCK_M).astype(np.int32)
    return np.array([f"b{r:04d}_{c:04d}" for r, c in zip(br, bc)], dtype=object)


def load_labels():
    """Label table as numpy columns, plus tile grid indices, sorted by tile with
    the table's own row major order kept inside each tile."""
    t = pq.read_table(LABELS_PATH, columns=LABEL_COLS)
    cols = {c: t.column(c).to_numpy(zero_copy_only=False) for c in LABEL_COLS}
    del t

    # Integer tile math off the global NLCD row, col rather than floats off x, y.
    grow = cols["row"].astype(np.int64) + WINDOW_OFFSETS[0]
    gcol = cols["col"].astype(np.int64) + WINDOW_OFFSETS[1]
    tile_key = (grow // TILE_PX) * 1000 + gcol // TILE_PX
    cols["tile_row"] = (grow % TILE_PX).astype(np.int32)
    cols["tile_col"] = (gcol % TILE_PX).astype(np.int32)
    del grow, gcol

    order = np.argsort(tile_key, kind="stable")
    cols = {c: v[order] for c, v in cols.items()}
    return cols, tile_key[order]


def read_tiles(tile_id):
    """The three years of one tile as (64, 2000, 2000) uint8 each, and the
    shared transform."""
    blocks, transform = [], None
    for year in YEARS:
        path = AE_DIR / f"AlphaEarth30m_Florida_{year}_{tile_id}.tif"
        if not path.exists():
            raise FileNotFoundError(f"{path} is missing but the label table has pixels in {tile_id}")
        with rasterio.open(path) as src:
            assert (src.count, src.width, src.height) == (N_EMBEDDING_DIMS, TILE_PX, TILE_PX), (
                f"{path.name}: {src.count} bands at {src.width}x{src.height}"
            )
            if transform is not None and src.transform != transform:
                raise AssertionError(f"{tile_id}: transforms differ across years")
            transform = src.transform
            blocks.append(src.read())
    return blocks, transform


def check_alignment(tile_id, transform, x, y, tile_row, tile_col):
    """Where the tif puts each stored x, y has to be the integer tile_row,
    tile_col worked out from row, col. Two independent routes to the same pixel."""
    assert transform.a == PIXEL_M and transform.e == -PIXEL_M, f"{tile_id}: not a 30 m grid"
    got_col = np.floor((x.astype(np.float64) - transform.c) / PIXEL_M).astype(np.int64)
    got_row = np.floor((transform.f - y.astype(np.float64)) / PIXEL_M).astype(np.int64)
    n_bad = int(np.sum((got_row != tile_row) | (got_col != tile_col)))
    if n_bad:
        raise AssertionError(f"{tile_id}: {n_bad:,} of {len(x):,} pixels land off their tile_row, tile_col")


def chunk_table(cols, sl, codes, tile_id):
    """One row group: label columns for rows sl, then the decoded embeddings."""
    label = cols["label"][sl]
    names = pa.array(np.asarray(LABEL_NAMES, dtype=object))
    arrays = [
        pa.array(cols["row"][sl]),
        pa.array(cols["col"][sl]),
        pa.array(cols["x"][sl]),
        pa.array(cols["y"][sl]),
        pa.array(cols[DIST_COL][sl]),
        pa.array(label),
        pa.DictionaryArray.from_arrays(pa.array(label), names),
        pa.array(cols["lc_2019"][sl]),
        pa.array(cols["lc_2024"][sl]),
        pa.array(cols["tile_row"][sl]),
        pa.array(cols["tile_col"][sl]),
        pa.array(np.full(len(label), tile_id, dtype=object), type=pa.string()),
    ]
    fields = [
        "row", "col", "x", "y", DIST_COL, "label", "label_name", "lc_2019", "lc_2024",
        "tile_row", "tile_col", "tile_id",
    ]
    for j, name in enumerate(EMB_COLS):
        arrays.append(pa.array(decode(codes[j])))
        fields.append(name)
    arrays.append(pa.array(block_ids(cols["x"][sl], cols["y"][sl]), type=pa.string()))
    fields.append("block_id")
    return pa.Table.from_arrays(arrays, names=fields)


def check_wetland(tile_id, wet):
    """
    The tile's wetland rows against the wetland only parquet. wet holds row,
    col, label, dist, block_id and the raw (192, n) codes for those rows.
    """
    old_path = WETLAND_DIR / f"{tile_id}.parquet"
    n_new = len(wet["row"])
    if not old_path.exists():
        if n_new:
            raise AssertionError(f"{tile_id}: {n_new:,} wetland rows here but no wetland parquet")
        return 0

    old = pq.read_table(old_path, columns=["row", "col", "label", DIST_COL, "block_id"])
    o_key = old.column("row").to_numpy().astype(np.int64) << 20 | old.column("col").to_numpy()
    n_key = wet["row"].astype(np.int64) << 20 | wet["col"]
    o_order, n_order = np.argsort(o_key), np.argsort(n_key)
    if len(o_key) != n_new or not np.array_equal(o_key[o_order], n_key[n_order]):
        n_only = np.setdiff1d(n_key, o_key).size
        o_only = np.setdiff1d(o_key, n_key).size
        raise AssertionError(
            f"{tile_id}: wetland pixel sets differ, {n_only:,} only in the new build, "
            f"{o_only:,} only in the wetland parquet"
        )

    def same(old_values, new_values):
        return np.array_equal(np.asarray(old_values)[o_order], np.asarray(new_values)[n_order])

    problems = []
    if not same(old.column("label").to_numpy(), wet["label"]):
        problems.append("label")
    if not same(old.column(DIST_COL).to_numpy(), wet["dist"]):
        problems.append("dist")
    if not same(old.column("block_id").to_numpy(zero_copy_only=False), wet["block_id"]):
        problems.append("block_id")
    del old

    # A year at a time so the biggest tile never holds all 192 old columns as float32.
    for k, year in enumerate(YEARS):
        names = EMB_COLS[k * N_EMBEDDING_DIMS:(k + 1) * N_EMBEDDING_DIMS]
        old_emb = pq.read_table(old_path, columns=names)
        for j, name in enumerate(names):
            new = decode(wet["codes"][k * N_EMBEDDING_DIMS + j])
            if not same(old_emb.column(name).to_numpy(), new):
                problems.append(name)
                break
        del old_emb

    if problems:
        raise AssertionError(f"{tile_id}: wetland rows differ from the wetland parquet in {problems}")
    return n_new


def main(dest_dir=DEST_DIR, only_tiles=None):
    assert LABELS_PATH.exists(), f"Missing {LABELS_PATH}, run build_labels.py 2024 --all-classes"
    dest_dir.mkdir(parents=True, exist_ok=True)

    t_start = time.time()
    cols, tile_key = load_labels()
    n_total = len(tile_key)
    print(f"{n_total:,} pixels in {LABELS_PATH} ({time.time() - t_start:.0f}s)")

    keys, starts = np.unique(tile_key, return_index=True)
    ends = np.append(starts[1:], n_total)
    print(f"{len(keys)} tiles")
    if only_tiles:
        ids = np.array([f"r{k // 1000:03d}_c{k % 1000:03d}" for k in keys])
        keep = np.isin(ids, only_tiles)
        keys, starts, ends = keys[keep], starts[keep], ends[keep]

    written, n_wet_checked = 0, 0
    nodata_by_year = np.zeros(len(YEARS), dtype=np.int64)
    dropped_by_label = np.zeros(CONTEXT_LABEL + 1, dtype=np.int64)
    label_counts = np.zeros(CONTEXT_LABEL + 1, dtype=np.int64)
    wetland_files_seen = set()

    for i, (key, s, e) in enumerate(zip(keys, starts, ends), 1):
        tile_id = f"r{key // 1000:03d}_c{key % 1000:03d}"
        tile = {c: v[s:e] for c, v in cols.items()}
        blocks, transform = read_tiles(tile_id)
        check_alignment(tile_id, transform, tile["x"], tile["y"], tile["tile_row"], tile["tile_col"])

        # Coverage first, over the whole tile, so the kept rows are known before
        # any row group is cut.
        r, c = tile["tile_row"], tile["tile_col"]
        nodata = np.zeros(e - s, dtype=bool)
        for k, block in enumerate(blocks):
            # Only band 0 to screen, then all 64 on the few that are zero there:
            # nodata is every band 0 at once, and reading 64 bands for 4M pixels
            # just to find a handful is most of the cost of the tile.
            cand = np.flatnonzero(block[0, r, c] == NODATA)
            if cand.size:
                yr_nodata = (block[:, r[cand], c[cand]] == NODATA).all(axis=0)
                nodata_by_year[k] += int(yr_nodata.sum())
                nodata[cand[yr_nodata]] = True
        if nodata.any():
            dropped_by_label += np.bincount(tile["label"][nodata], minlength=CONTEXT_LABEL + 1)
            tile = {c: v[~nodata] for c, v in tile.items()}
            r, c = tile["tile_row"], tile["tile_col"]
        n = len(r)

        wet_idx = np.flatnonzero(tile["label"] != CONTEXT_LABEL)
        wet = {
            "row": tile["row"][wet_idx], "col": tile["col"][wet_idx],
            "label": tile["label"][wet_idx], "dist": tile[DIST_COL][wet_idx],
            "codes": np.empty((len(EMB_COLS), len(wet_idx)), dtype=np.uint8),
            "block_id": np.empty(len(wet_idx), dtype=object),
        }

        dest = dest_dir / f"{tile_id}.parquet"
        writer = None
        try:
            for a in range(0, n, CHUNK):
                b = min(a + CHUNK, n)
                codes = np.concatenate([blk[:, r[a:b], c[a:b]] for blk in blocks], axis=0)
                table = chunk_table(tile, slice(a, b), codes, tile_id)

                in_chunk = wet_idx[(wet_idx >= a) & (wet_idx < b)]
                pos = np.searchsorted(wet_idx, in_chunk)
                wet["codes"][:, pos] = codes[:, in_chunk - a]
                wet["block_id"][pos] = table.column("block_id").to_numpy(zero_copy_only=False)[in_chunk - a]

                if writer is None:
                    writer = pq.ParquetWriter(dest, table.schema, compression="snappy")
                writer.write_table(table)
                del table, codes
        finally:
            if writer is not None:
                writer.close()
        del blocks

        assert pq.ParquetFile(dest).metadata.num_rows == n, f"{dest.name}: row count changed"
        n_wet_checked += check_wetland(tile_id, wet)
        if (WETLAND_DIR / f"{tile_id}.parquet").exists():
            wetland_files_seen.add(f"{tile_id}.parquet")
        del wet

        written += n
        label_counts += np.bincount(tile["label"], minlength=CONTEXT_LABEL + 1)
        elapsed = time.time() - t_start
        eta = (n_total - e) * elapsed / max(e, 1)
        print(
            f"  [{i:>2}/{len(keys)}] {tile_id}  {n:>9,} rows  {len(wet_idx):>9,} wetland checked  "
            f"{int(nodata.sum()):>7,} no coverage  eta {eta / 60:5.1f} min",
            flush=True,
        )

    missed = {p.name for p in WETLAND_DIR.glob("*.parquet")} - wetland_files_seen
    if missed and not only_tiles:
        raise AssertionError(f"wetland parquet tiles never visited: {sorted(missed)}")

    size = sum(p.stat().st_size for p in dest_dir.glob("*.parquet")) / 1e9
    print(f"\nWrote {written:,} rows to {dest_dir} in {(time.time() - t_start) / 60:.1f} min, {size:.1f} GB")
    print(f"wetland rows matched to the wetland parquet: {n_wet_checked:,}")
    print("no AlphaEarth coverage, by year: " + "  ".join(
        f"{y} {n:,}" for y, n in zip(YEARS, nodata_by_year)))
    print("dropped for no coverage, by label: " + "  ".join(
        f"{k} {n:,}" for k, n in enumerate(dropped_by_label)))
    for k, name in enumerate(LABEL_NAMES):
        print(f"  label {k} {name:<36} {label_counts[k]:>12,}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--dest", type=Path, default=DEST_DIR)
    ap.add_argument("--tiles", nargs="+", help="only these tile ids, e.g. r039_c058, for a dry run")
    args = ap.parse_args()
    main(args.dest, args.tiles)
