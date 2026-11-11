"""Pass@k: the chance that at least one of k attempts is correct.

Estimated from n >= k sampled attempts per problem, of which c are correct,
with the unbiased estimator of Chen et al. (2021), as used by Yue et al. (2025):

    pass@k = 1 - C(n - c, k) / C(n, k)

Evaluation plan: n = 256 samples per problem, k = 1, 2, 4, ..., 128.
"""

import numpy as np
import pandas as pd


def pass_at_k(n, c, k):
    """Estimated pass@k for one problem with `c` correct out of `n` attempts.

    Returns a float in [0, 1]. Requires 1 <= k <= n.
    """
    raise NotImplementedError


def pass_at_k_curve(table, ks):
    """Mean pass@k per bin, for every k in `ks`.

    `table` has one row per problem with columns "bin", "n" and "n_correct".
    Returns a DataFrame with one row per bin and one column per k.
    """
    raise NotImplementedError
