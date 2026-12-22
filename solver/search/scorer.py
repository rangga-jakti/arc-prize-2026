# solver/search/scorer.py
import numpy as np


def _as_grid(grid):
    """Return grid as a 2D int array, or None if it is not a valid grid.

    ARC grids are non-empty rectangles of ints. Anything else (empty,
    ragged, nested deeper, non-numeric) scores 0 instead of raising or
    producing NaN, which would silently corrupt result sorting.
    """
    if not isinstance(grid, (list, tuple)) or not grid:
        return None
    width = None
    for row in grid:
        if not isinstance(row, (list, tuple)) or not row:
            return None
        if width is None:
            width = len(row)
        elif len(row) != width:
            return None
    try:
        return np.asarray(grid, dtype=int)
    except (TypeError, ValueError):
        return None


def _score_arrays(pred, exp):
    if pred is None or exp is None or pred.shape != exp.shape:
        return 0.0
    return float(np.count_nonzero(pred == exp) / exp.size)


def score_prediction(predicted, expected):
    """
    Hitung seberapa cocok predicted vs expected grid.
    Return nilai 0.0 - 1.0 (1.0 = perfect match).
    Grid kosong atau tidak valid return 0.0.
    """
    # Cheap shape check first: most candidate transforms produce the
    # wrong shape, and this avoids building arrays for them.
    if isinstance(predicted, (list, tuple)) and isinstance(expected, (list, tuple)):
        if len(predicted) != len(expected):
            return 0.0
        if predicted and expected:
            first_p, first_e = predicted[0], expected[0]
            if isinstance(first_p, (list, tuple)) and isinstance(first_e, (list, tuple)):
                if len(first_p) != len(first_e):
                    return 0.0
    return _score_arrays(_as_grid(predicted), _as_grid(expected))


def is_perfect(predicted, expected):
    return score_prediction(predicted, expected) == 1.0


def score_against_all_pairs(transform_fn, train_pairs):
    """
    Test satu transformasi terhadap semua training pairs.
    Return rata-rata score. Expected grids are converted once here
    instead of once per candidate transform.
    """
    if not train_pairs:
        return 0.0
    expected = [_as_grid(pair['output']) for pair in train_pairs]
    total = 0.0
    for pair, exp in zip(train_pairs, expected):
        try:
            result = transform_fn(pair['input'])
        except Exception:
            continue
        total += _score_arrays(_as_grid(result), exp)
    return total / len(train_pairs)
