"""
Scans the source parquet data for true population class counts and per-block_id row counts.
models.SimpleLinearModel's pos_weight and fold.assign_fold's both need these.

Reads only label and block_id, skipping the AE embedding cols. 
Run directly (python population_stats.py) to (re)build data/population_stats.json.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pyarrow.compute as pc
import pyarrow.dataset as ds

from label_utils import CONTEXT_LABEL, binarize_label

SOURCE_PARQUET_PATH = "data/alphaearth_wetland_joined_2019_2020"
POPULATION_STATS_PATH = "data/population_stats_2019_2020.json"

# (positive, negative) per label horizon. A mismatch means the label
# binarization is wrong before anything else. Keyed by the horizon suffix of the
# source directory, since the same scan now runs over more than one of them.
EXPECTED_TOTALS = {
    "2019_2024": (165_908, 59_101_423),
    "2019_2020": (30_128, 59_237_203),
    # Wetland in both 2019 and 2022, labeled by 2024, from build_joined_2022_2024.py.
    # First built by an uncommitted rebase_arrays.py; the rebuild has to land on the
    # same counts.
    "2022_2024": (65_245, 58_931_894),
}
# alphaearth_all_joined_2019_2024 also ends in 2019_2024 and is held to the same
# totals on purpose: its context rows are counted apart, so what is left has to
# be the wetland population exactly.


def compute_population_stats(source_parquet_path):
    """
    Returns a dict with total_rows, total_positive, total_negative,
    total_context, and block_row_counts (dict block_id (str, e.g. "b0239_0323")
    -> row count, what folds.assign_folds needs for its greedy balancer).

    total_context counts label 3 rows, the pixels that were not wetland in the
    base year. They are neither positive nor negative, so total_negative leaves
    them out. block_row_counts counts every row, context included, since that is
    what build_arrays checks the block spans against.
    """
    dataset = ds.dataset(source_parquet_path, format="parquet")
    table = dataset.to_table(columns=["label", "block_id"])

    raw_label = table.column("label").to_numpy(zero_copy_only=False)

    y = binarize_label(raw_label)
    total_rows = len(raw_label)
    total_positive = int(np.sum(y == 1))
    total_context = int(np.sum(raw_label == CONTEXT_LABEL))
    total_negative = total_rows - total_positive - total_context

    # value_counts in arrow rather than np.unique on the strings: at 156M rows the
    # object array alone is several GB and the sort takes minutes.
    vc = pc.value_counts(table.column("block_id").combine_chunks())
    block_row_counts = dict(sorted(
        (str(b), int(c))
        for b, c in zip(vc.field("values").to_pylist(), vc.field("counts").to_pylist())
    ))

    return {
        "source_parquet_path": str(source_parquet_path),
        "total_rows": total_rows,
        "total_positive": total_positive,
        "total_negative": total_negative,
        "total_context": total_context,
        "block_row_counts": block_row_counts,
        "built_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }


def save_population_stats(stats, out_path):
    """block_id is already a string (JSON's only allowed dict key type), so
    block_row_counts round trips through json.dump/load as is."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with open(out_path, "w") as f:
        json.dump(stats, f, indent=2)


def load_population_stats(path=POPULATION_STATS_PATH):
    """Loads population_stats.json."""
    with open(path) as f:
        stats = json.load(f)
    return stats


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--source", default=SOURCE_PARQUET_PATH)
    ap.add_argument("--out", default=POPULATION_STATS_PATH)
    args = ap.parse_args()

    stats = compute_population_stats(args.source)
    save_population_stats(stats, args.out)

    print(f"total rows: {stats['total_rows']:,}")
    print(f"total positive (label==1, converted to developed): {stats['total_positive']:,}")
    print(f"total negative (label==0 or 2): {stats['total_negative']:,}")
    print(f"total context (label==3, not wetland in the base year): {stats['total_context']:,}")
    print(f"unique blocks: {len(stats['block_row_counts']):,}")

    horizon = next((h for h in EXPECTED_TOTALS if args.source.endswith(h)), None)
    if horizon is None:
        print(f"no expected counts on record for {args.source}, nothing to check against")
        return

    expected = EXPECTED_TOTALS[horizon]
    if (stats["total_positive"], stats["total_negative"]) != expected:
        print(
            f"WARNING: counts do not match the expected "
            f"{expected[0]:,} positive / {expected[1]:,} negative "
            f"for the {horizon} horizon. Check the label binarization before "
            f"trusting anything downstream of this file."
        )
    else:
        print(f"counts match the expected {horizon} totals")


if __name__ == "__main__":
    main()
