"""
Stage one of the hurdle model as a Vision Transformer over cells, under the same
spatially blocked CV as hurdle_model_train.py classify:

    python vit_classify.py

Task is the same as there: does a cell have any 2019 wetland developed by 2024
(n_developed > 0). Conversion to other, not developed, land counts as negative.
The model is models.CellVisionTransformerClassifier. It sees each cell as an
image of its 30 m pixels instead of the per cell mean and std the MLP classifier
gets.

IMAGE_CONFIG picks the image size:
    "300m": 10 by 10 pixel images, one token per pixel, 100 tokens.
    "3km": 100 by 100 pixel images, one token per 10 by 10 pixel (300 m) patch,
        100 tokens.

Run order from scratch:
    python population_stats.py
    python build_arrays.py
    python build_cells.py --cell-size-m 300     (or 3000 for the 3 km config)
    python vit_classify.py

Folds, seed, cells and the label are the hurdle classify ones, so a fold's val
cells and their order match BASELINE_DIR's and the two val_preds.npz join on
cell_idx. The fold summary prints the baseline's per fold AUPRC next to this
run's when BASELINE_DIR was trained on the same cells and folds.

Memory: emb.npy is held resident (22.8 GB) next to the cell artifact, so this
needs about 30 GB of RAM free.

Final epoch weights are scored, no early stopping: picking the epoch off val_loss
lets the val fold choose the model.
"""

import json
from pathlib import Path
import shutil

import numpy as np
import pandas as pd
import pytorch_lightning as pl
import torch
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.loggers import CSVLogger

import arrays as array_io
import datasets
import models
import reporting
from features import YEARS_2017_2019
from population_stats import load_population_stats
from folds import (SPLIT_CENTER, GEOGRAPHIC_FOLD_NAMES, assign_folds, assign_geographic_folds,
                   assign_random_folds)

POPULATION_STATS_PATH = "data/population_stats_2019_2024.json"
N_YEARS = len(YEARS_2017_2019)

# Which image size to train on, a key of IMAGE_CONFIGS. Everything that differs
# between the two lives in that dict, so swapping is this one line.
IMAGE_CONFIG = "3km"

# cell_dir: the build_cells.py artifact. Its cell_size_px sets the image edge.
# patch_px: pixels per patch edge, so tokens are (img_px / patch_px)**2.
# baseline_dir: the mean and std MLP classifier on the same cells, BCE, blocked
#     folds. None skips the comparison.
#
# 3 km is 3,000 m, exactly 100 pixels a side, so 10,000 pixels per image. One
# token per pixel would mean attention over 10,000 tokens, a 10,000 by 10,000
# matrix per head per image, about 0.8 GB per image in fp16 against a 15 GB T4.
# 10 by 10 pixel patches bring it back to 100 tokens of 300 m each, the same
# sequence length as the 300 m config, and each token is then a flattened
# 300 m square of 19,400 values (100 pixels times 194 channels).
#
# Batch sizes: a 3 km image is 100 times the pixels of a 300 m one, and there
# are only about 19k train images a fold, so 64 per batch gives about 300 steps
# an epoch where 1,024 would give 19.
IMAGE_CONFIGS = {
    "300m": {
        "cell_dir": "data/cells_2019_2024_300m",
        "patch_px": 1,
        "batch_size": 1024,
        "val_batch_size": 4096,
        "baseline_dir": Path("results/hurdle_clf_mlp_300m_bce"),
    },
    "3km": {
        "cell_dir": "data/cells_2019_2024_3km",
        "patch_px": 10,
        "batch_size": 64,
        "val_batch_size": 256,
        "baseline_dir": Path("results/hurdle_clf_mlp_3km_bce"),
    },
}
IMG_CFG = IMAGE_CONFIGS[IMAGE_CONFIG]
CELL_DIR = IMG_CFG["cell_dir"]
BASELINE_DIR = IMG_CFG["baseline_dir"]

RESULTS_DIR = Path(f"results/vit_clf_{IMAGE_CONFIG}")

SEED = 0

# Same schemes as hurdle_model_train.py, see the comment there.
FOLD_SCHEME = "blocked"
BLOCKED_N_SPLITS = 5
SEEDED_SCHEMES = ("blocked", "blocked_random")
N_SPLITS = BLOCKED_N_SPLITS if FOLD_SCHEME in SEEDED_SCHEMES else 2

if FOLD_SCHEME != "blocked":
    RESULTS_DIR = RESULTS_DIR.with_name(f"{RESULTS_DIR.name}_{FOLD_SCHEME}")

FOLD_SPEC = (
    {"scheme": FOLD_SCHEME, "n_splits": N_SPLITS, "seed": SEED,
     "assignment": "greedy into the fold with fewest wetland pixels" if FOLD_SCHEME == "blocked"
                   else "each block uniformly random over the folds"}
    if FOLD_SCHEME in SEEDED_SCHEMES else
    {"scheme": FOLD_SCHEME, "n_splits": N_SPLITS, "center_lat_lon": list(SPLIT_CENTER),
     "fold_names": list(GEOGRAPHIC_FOLD_NAMES[FOLD_SCHEME]),
     "center": "2019 wetland pixel median, half the wetland on each side",
     "block_side": "each 10 km block goes whole to the side its square center is on"}
)

# Architecture. Everything but the patch size is shared by both image configs.
PATCH_PX = IMG_CFG["patch_px"]
DIM = 128
DEPTH = 4
N_HEADS = 4
MLP_RATIO = 4
DROPOUT = 0.1

MAX_EPOCHS = 20
# Lower than the MLP's 1e-3 and with real weight decay, the usual AdamW setting
# for a ViT. Attention logits blow up more easily than an MLP's activations.
LR = 3e-4
WEIGHT_DECAY = 0.05

# GAMMA None is plain BCE, matching BASELINE_DIR. Set a float for focal loss.
GAMMA = None
ALPHA = None  # Must be None when GAMMA is None.
POS_WEIGHT = None

BATCH_SIZE = IMG_CFG["batch_size"]
# None trains at each fold's natural rate: about 3% of 300 m cells have any
# conversion, about 29% of 3 km cells. Set an int to stratify.
POS_PER_BATCH = None
STEPS_PER_EPOCH = None

# Lower than hurdle's 8192 in both configs: the dense images for a batch sit on
# the GPU in float32, and at 3 km 256 of them are already 2 GB.
VAL_BATCH_SIZE = IMG_CFG["val_batch_size"]

# 1 keeps every train cell. Val always keeps every cell regardless.
MIN_WETLAND_TRAIN = 1

# The confusion matrix threshold is the one that reaches this recall on the
# fold's train cells, then applied unchanged to val.
RECALL_TARGET = 0.5

NUM_WORKERS = 0

# Mixed precision on the GPU uses the T4's tensor cores, several times faster
# than float32 for the attention and MLP matmuls. Weights and the loss stay float32.
PRECISION = "16-mixed" if torch.cuda.is_available() else "32-true"

LOSS_NAME = "focal loss" if GAMMA is not None else "BCE loss"
CLASS_LABELS = ("no conversion", "any conversion")


def assign_scheme_folds(scheme, population_stats, cell_manifest):
    """dict block_id to fold for one FOLD_SCHEME value. Copied from
    hurdle_model_train.py so the two stay independent; keep them in step."""
    if scheme == "blocked":
        return assign_folds(population_stats["block_row_counts"], BLOCKED_N_SPLITS, SEED)
    if scheme == "blocked_random":
        return assign_random_folds(population_stats["block_row_counts"].keys(), BLOCKED_N_SPLITS, SEED)
    origin = cell_manifest["block_origin_window"]
    if origin["block_m"] != 10_000:
        raise AssertionError(f"block grid is {origin['block_m']} m, folds.BLOCK_M assumes 10 km")
    return assign_geographic_folds(cell_manifest["block_ids"], (origin["u0"], origin["v0"]), scheme)


def load_checked_cells():
    """The cell artifact, its manifest, fold_code and the provenance block for the
    run manifest, after the label horizon checks. Copied from
    hurdle_model_train.py."""
    cells, cell_manifest = datasets.load_cells(CELL_DIR)
    src = cell_manifest["source_manifest"]
    stats = cell_manifest["stats"]
    print(
        f"cells: {stats['n_cells']:,} at {cell_manifest['cell_size_m']} m, built "
        f"{cell_manifest['built_utc']} at commit {(cell_manifest['git_commit'] or '?')[:9]}, "
        f"from {cell_manifest['source_array_dir']} built {src['built_utc']}"
    )
    print(
        f"{stats['n_cells_with_any_developed']:,} cells "
        f"({stats['share_cells_with_any_developed']:.2%}) have any conversion"
    )

    population_stats = load_population_stats(POPULATION_STATS_PATH)
    # Row count, positive count and source parquet together pin the label horizon.
    if population_stats["total_rows"] != src["total_rows"]:
        raise AssertionError(
            f"{POPULATION_STATS_PATH} has {population_stats['total_rows']:,} rows, the "
            f"cells' source arrays have {src['total_rows']:,}. One of them is stale."
        )
    if population_stats["total_positive"] != int(cells["n_developed"].sum()):
        raise AssertionError(
            f"{POPULATION_STATS_PATH} has {population_stats['total_positive']:,} positives, "
            f"the cells hold {int(cells['n_developed'].sum()):,}. Different label horizons."
        )
    if population_stats["source_parquet_path"] != src["source_parquet_path"]:
        raise AssertionError(
            f"{POPULATION_STATS_PATH} was scanned from {population_stats['source_parquet_path']} "
            f"but the cells come from {src['source_parquet_path']}."
        )

    fold_assignment = assign_scheme_folds(FOLD_SCHEME, population_stats, cell_manifest)
    fold_code = array_io.fold_of_code(cell_manifest, fold_assignment)
    if FOLD_SCHEME in SEEDED_SCHEMES:
        per_fold = np.bincount(fold_code[fold_code >= 0], minlength=N_SPLITS).tolist()
        print(f"\n=== {FOLD_SCHEME}, seed {SEED}, {N_SPLITS} folds, blocks per fold {per_fold} ===")
    else:
        names = GEOGRAPHIC_FOLD_NAMES[FOLD_SCHEME]
        print(f"\n=== {FOLD_SCHEME} at {SPLIT_CENTER[0]:.4f}, {SPLIT_CENTER[1]:.4f}: fold 0 "
              f"validates on the {names[0]} ({int((fold_code == 0).sum())} blocks), fold 1 on "
              f"the {names[1]} ({int((fold_code == 1).sum())} blocks) ===")

    provenance = {
        "path": str(CELL_DIR),
        "cell_size_m": cell_manifest["cell_size_m"],
        "built_utc": cell_manifest["built_utc"],
        "git_commit": cell_manifest["git_commit"],
        "n_cells": stats["n_cells"],
        "share_cells_with_any_developed": stats["share_cells_with_any_developed"],
        "source_arrays": src,
    }
    return cells, cell_manifest, fold_code, provenance


def make_model(img_px):
    return models.CellVisionTransformerClassifier(
        n_years=N_YEARS, img_px=img_px, patch_px=PATCH_PX, dim=DIM, depth=DEPTH,
        n_heads=N_HEADS, mlp_ratio=MLP_RATIO, dropout=DROPOUT, lr=LR,
        weight_decay=WEIGHT_DECAY, gamma=GAMMA, alpha=ALPHA, pos_weight=POS_WEIGHT,
    )


def run_classify_fold(fold_idx, data_module, fold_dir):
    """
    Trains one fold for MAX_EPOCHS, writes its plots and predictions into
    fold_dir. Returns (fold score dict, list of n_wetland bin rows).
    """
    model = make_model(data_module.pixels["img_px"])

    fold_dir.mkdir(parents=True, exist_ok=True)
    logger = CSVLogger(save_dir=str(fold_dir.parent), name=f"fold_{fold_idx}")
    # monitor=None keeps only the most recent epoch, which after fit is the final one.
    checkpoint = ModelCheckpoint(monitor=None, save_top_k=1)

    trainer = pl.Trainer(
        max_epochs=MAX_EPOCHS,
        callbacks=[checkpoint],
        logger=logger,
        enable_progress_bar=True,
        accelerator="auto",
        precision=PRECISION,
    )
    trainer.fit(model, datamodule=data_module)
    epochs_run = trainer.current_epoch

    final_model = models.CellVisionTransformerClassifier.load_from_checkpoint(
        checkpoint.best_model_path
    )
    # load_from_checkpoint lands on the CPU, and a CPU pass over 230k cells of 100
    # tokens is slow.
    if torch.cuda.is_available():
        final_model = final_model.cuda()

    prob, target, n_wet = reporting.get_image_predictions(final_model, data_module.val_dataloader())
    labels = target > 0
    # target and cell_idx ride along so stage two can join on them later.
    np.savez(fold_dir / "val_preds.npz", prob=prob, any=labels, target=target,
             n_wetland=n_wet, cell_idx=data_module.val_idx)

    train_prob, train_target, train_n_wet = reporting.get_image_predictions(
        final_model, data_module.train_eval_dataloader()
    )
    train_labels = train_target > 0
    np.savez(fold_dir / "train_preds.npz", prob=train_prob, any=train_labels,
             target=train_target, n_wetland=train_n_wet, cell_idx=data_module.train_idx)

    metrics_csvs = sorted(fold_dir.glob("**/metrics.csv"))
    if metrics_csvs:
        reporting.plot_loss_curve(
            metrics_csvs[-1], fold_dir / "loss_curve.png",
            f"Fold {fold_idx}: training and validation loss", ylabel=LOSS_NAME,
        )

    threshold = reporting.threshold_at_recall(train_labels, train_prob, RECALL_TARGET)
    reporting.plot_confusion_matrix(
        labels, prob, threshold=threshold, out_path=fold_dir / "confusion_matrix.png",
        title=f"Fold {fold_idx}: any conversion per cell, cut at {RECALL_TARGET:.0%} train recall",
        display_labels=CLASS_LABELS,
    )
    reporting.plot_pr_curve_train_val(
        train_labels, train_prob, labels, prob, out_path=fold_dir / "pr_curve.png",
        title=f"Fold {fold_idx}: precision recall, any conversion in the cell",
    )

    fold_score = reporting.score_fold(labels, prob, threshold=threshold)
    train_score = reporting.score_fold(train_labels, train_prob, threshold=threshold)
    fold_score.update({f"train_{k}": v for k, v in train_score.items()})
    fold_score[f"precision_at_recall_{RECALL_TARGET}"] = reporting.precision_at_recall(
        labels, prob, RECALL_TARGET
    )

    bin_rows = [{"fold": fold_idx, "model": "classifier", **r}
                for r in reporting.auprc_by_n_wetland(labels, prob, n_wet)]

    fold_score.update({
        "fold": fold_idx,
        "threshold": threshold,
        "epochs_run": epochs_run,
        "checkpoint_path": checkpoint.best_model_path,
        "n_train_cells": int(data_module.train_idx.size),
        "n_val_cells": int(data_module.val_idx.size),
        "n_val_positive_cells": int(labels.sum()),
        "batch_positive_rate": data_module.batch_positive_rate,
        "gamma": GAMMA,
        "alpha": ALPHA,
        "pos_weight": POS_WEIGHT,
        "scalar_mean": data_module.scalar_mean.tolist(),
        "scalar_std": data_module.scalar_std.tolist(),
        "pixel_dist_mean": float(data_module.dist_mean),
        "pixel_dist_std": float(data_module.dist_std),
    })
    return fold_score, bin_rows


def baseline_comparison(all_fold_rows, cell_manifest):
    """
    Per fold val AUPRC next to BASELINE_DIR's, or None if there is no usable
    baseline. Checks the baseline read the same cells build, the same fold scheme
    and the same val cells in the same order, so the rows compare like for like.
    """
    if BASELINE_DIR is None or not (BASELINE_DIR / "manifest.json").exists():
        print(f"\nno baseline at {BASELINE_DIR}, skipping the comparison")
        return None
    with open(BASELINE_DIR / "manifest.json") as fh:
        other = json.load(fh)
    other_scheme = other.get("folds_spec", {"scheme": "blocked"})["scheme"]
    if other["cells"]["built_utc"] != cell_manifest["built_utc"] or other_scheme != FOLD_SCHEME:
        print(f"\n{BASELINE_DIR} was trained on cells built {other['cells']['built_utc']} with "
              f"{other_scheme} folds, this run is {cell_manifest['built_utc']} with {FOLD_SCHEME}. "
              f"Skipping the comparison.")
        return None

    base = pd.read_csv(BASELINE_DIR / "fold_summary.csv")
    rows = []
    for row in all_fold_rows:
        f = row["fold"]
        z = np.load(BASELINE_DIR / f"fold_{f}" / "val_preds.npz")
        ours = np.load(RESULTS_DIR / f"fold_{f}" / "val_preds.npz")
        if not np.array_equal(z["cell_idx"], ours["cell_idx"]):
            raise AssertionError(f"fold {f} val cells differ from {BASELINE_DIR}'s")
        b = base.loc[base["fold"] == f].iloc[0]
        rows.append({
            "fold": f,
            "positive_rate": row["positive_rate"],
            "vit_auprc": row["auprc"],
            "baseline_auprc": float(b["auprc"]),
            f"vit_precision_at_recall_{RECALL_TARGET}": row[f"precision_at_recall_{RECALL_TARGET}"],
            f"baseline_precision_at_recall_{RECALL_TARGET}":
                reporting.precision_at_recall(z["any"], z["prob"], RECALL_TARGET),
        })
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS_DIR / "baseline_comparison.csv", index=False)
    print(f"\n=== val AUPRC, ViT against {other['model']} ({other['loss']}) on the same cells ===")
    print(df.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"mean AUPRC gain {(df['vit_auprc'] - df['baseline_auprc']).mean():+.4f}")
    return df


def run_classify(cells, cell_manifest, fold_code, provenance, pixels):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    run_manifest = {
        "task": "any 2019 wetland developed by 2024, per cell (n_developed > 0)",
        "model": models.CellVisionTransformerClassifier.__name__,
        "image_config": IMAGE_CONFIG,
        "architecture": {
            "image":f"{pixels['img_px']} by {pixels['img_px']} pixels of 30 m, one cell",
            "pixel_channels": "192 embedding values (2017 to 2019), z scored log1p dist, wetland flag",
            "patch_px": PATCH_PX, "dim": DIM, "depth": DEPTH, "n_heads": N_HEADS,
            "mlp_ratio": MLP_RATIO, "dropout": DROPOUT,
            "head_input": "[CLS] output plus the 3 cell scalars",
            "attention_mask": "patches with no wetland pixel",
        },
        "loss": LOSS_NAME,
        "gamma": GAMMA,
        "alpha": ALPHA,
        "pos_weight": POS_WEIGHT,
        "seed": SEED,
        "folds_spec": FOLD_SPEC,
        "n_splits": N_SPLITS,
        "max_epochs": MAX_EPOCHS,
        "checkpoint_scored": "final epoch, no early stopping",
        "lr": LR,
        "weight_decay": WEIGHT_DECAY,
        "precision": PRECISION,
        "batch_size": BATCH_SIZE,
        "pos_per_batch": POS_PER_BATCH,
        "steps_per_epoch": STEPS_PER_EPOCH,
        "min_wetland_train": MIN_WETLAND_TRAIN,
        "recall_target_for_threshold": RECALL_TARGET,
        "scalars": list(datasets.CELL_SCALARS),
        "pixel_dist": "log1p meters, z scored over each fold's train cell pixels",
        "cells": provenance,
        "baseline_dir": str(BASELINE_DIR) if BASELINE_DIR is not None else None,
        "folds": {},
    }

    all_fold_rows, all_bin_rows = [], []
    for fold_idx in range(N_SPLITS):
        print(f"\n--- fold {fold_idx} ---")
        data_module = datasets.CellImageDataModule(
            cells, cell_manifest, pixels, fold_code, fold_idx,
            batch_size=BATCH_SIZE, val_batch_size=VAL_BATCH_SIZE,
            min_wetland_train=MIN_WETLAND_TRAIN, pos_per_batch=POS_PER_BATCH,
            steps_per_epoch=STEPS_PER_EPOCH, num_workers=NUM_WORKERS, seed=SEED,
        )
        data_module.setup()

        train_rate = float((cells["n_developed"][data_module.train_idx] > 0).mean())
        print(
            f"batches: {len(data_module.train_sampler):,} per epoch at {BATCH_SIZE} cells, "
            f"{data_module.batch_positive_rate:.2%} positive, against {train_rate:.2%} in "
            f"the fold's train cells. loss: {LOSS_NAME}, gamma {GAMMA}, alpha {ALPHA}, "
            f"pos_weight {POS_WEIGHT}"
        )

        fold_score, bin_rows = run_classify_fold(
            fold_idx, data_module, RESULTS_DIR / f"fold_{fold_idx}"
        )
        all_fold_rows.append(fold_score)
        all_bin_rows += bin_rows
        run_manifest["folds"][fold_idx] = {
            "n_train_cells": fold_score["n_train_cells"],
            "n_val_cells": fold_score["n_val_cells"],
            "val_positive_rate": fold_score["positive_rate"],
            "train_positive_rate": fold_score["train_positive_rate"],
            "batch_positive_rate": fold_score["batch_positive_rate"],
            "threshold": fold_score["threshold"],
            "epochs_run": fold_score["epochs_run"],
            "scalar_mean": fold_score["scalar_mean"],
            "scalar_std": fold_score["scalar_std"],
            "pixel_dist_mean": fold_score["pixel_dist_mean"],
            "pixel_dist_std": fold_score["pixel_dist_std"],
        }

    with open(RESULTS_DIR / "manifest.json", "w") as f:
        json.dump(run_manifest, f, indent=2)

    fold_dirs = [RESULTS_DIR / f"fold_{i}" for i in range(N_SPLITS)]
    metrics_csvs = [c for d in fold_dirs for c in sorted(d.glob("**/metrics.csv"))[-1:]]
    if metrics_csvs:
        reporting.plot_mean_loss_curve(
            metrics_csvs, RESULTS_DIR / "loss_curve_mean.png",
            f"Mean training and validation loss over {N_SPLITS} spatially blocked folds",
            ylabel=LOSS_NAME,
        )

    fold_preds = []
    for d in fold_dirs:
        tr, va = np.load(d / "train_preds.npz"), np.load(d / "val_preds.npz")
        fold_preds.append((tr["any"], tr["prob"], va["any"], va["prob"]))
    reporting.plot_mean_pr_curve(
        fold_preds, RESULTS_DIR / "pr_curve_mean.png",
        f"Mean precision recall over {N_SPLITS} folds, any conversion in the cell",
        chance_unit="cells",
    )

    print("\n=== fold summary ===")
    print(f"precision, recall and f1 are at each fold's {RECALL_TARGET:.0%} train recall threshold")
    reporting.write_fold_summary(all_fold_rows, RESULTS_DIR / "fold_summary.csv")

    bins = pd.DataFrame(all_bin_rows)
    bins.to_csv(RESULTS_DIR / "auprc_by_n_wetland.csv", index=False)
    print("\n=== val AUPRC by n_wetland bin, mean across folds ===")
    print(bins.groupby(["n_wetland_bin", "model"], sort=False)[["n_cells", "positive_rate", "auprc"]]
          .mean().unstack("model").to_string())

    baseline_comparison(all_fold_rows, cell_manifest)

    best_fold = max(all_fold_rows, key=lambda row: row["auprc"])
    shutil.copy2(Path(best_fold["checkpoint_path"]), RESULTS_DIR / "best_model.ckpt")


def main():
    pl.seed_everything(SEED, workers=True)
    cells, cell_manifest, fold_code, provenance = load_checked_cells()
    pixels = datasets.load_cell_pixels(CELL_DIR, cell_manifest)
    run_classify(cells, cell_manifest, fold_code, provenance, pixels)


if __name__ == "__main__":
    main()
