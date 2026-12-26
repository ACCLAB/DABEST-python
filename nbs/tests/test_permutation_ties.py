import numpy as np
import pandas as pd

from dabest import PermutationTest, load


def test_permutation_includes_both_extremes():
    result = PermutationTest([0, 1, 2], [3, 4, 5], "mean_diff", permutation_count=200)
    # Only the original split and its reverse attain a difference of 3.
    assert np.any(result.permutations == 3)
    assert np.any(result.permutations == -3)
    assert result.pvalue == np.mean(np.abs(result.permutations) == 3)


def test_zero_delta_delta_includes_ties():
    df = pd.DataFrame({
        "value": [0, 1, 2, 3, 4, 5, 0, 2, 3, 3, 5, 6],
        "visit": np.repeat(["a", "b", "a", "b"], 3),
        "group": np.repeat(["x", "y"], 6),
    })
    result = load(df, x=["visit", "group"], y="value", delta2=True,
                  experiment="group", resamples=200).mean_diff.delta_delta
    assert result.difference == 0
    assert result.pvalue_permutation == 1


def test_zero_mini_meta_includes_ties():
    df = pd.DataFrame({"a": [0, 1, 2], "b": [0, 1, 2],
                       "c": [0, 2, 3], "d": [0, 2, 3]})
    result = load(df, idx=(("a", "b"), ("c", "d")), mini_meta=True,
                  resamples=200).mean_diff.mini_meta
    assert result.difference == 0
    assert result.pvalue_permutation == 1
