"""
One place to binarize the raw three valued NLCD label, used by the population
scan, and both dataset streams. 
"""

import numpy as np

# Raw label for pixels that were not wetland in the base year. They only exist in
# the all pixel artifacts (build_labels.py --all-classes) and are there as spatial
# context, never as training rows for the wetland conversion target.
CONTEXT_LABEL = 3


def binarize_label(raw_label):
    """raw_label: array-like of {0, 1, 2}. Returns float32 array of {0.0, 1.0}."""
    return (np.asarray(raw_label) == 1).astype(np.float32)
