"""Missing values in the low-level API must never break a pair.

For paired data, an observation is removed together with its counterpart (a "complete pair"
analysis); unpaired data keep removing missing values from each group separately.
Covers `TwoGroupsEffectSize`, `PermutationTest` and `effsize.cohens_d` / `hedges_g` /
`two_group_difference`, and checks that they agree with `dabest.load()`.
"""
import warnings

import numpy as np
import pandas as pd
import pytest

import dabest
from dabest import PermutationTest, TwoGroupsEffectSize
from dabest._stats_tools import effsize

EFFECT_SIZES = ["mean_diff", "median_diff", "cohens_d", "hedges_g"]
PAIRED = ["baseline", "sequential"]
N = 14
KW = dict(resamples=300, permutation_count=300)

# (positions missing in control, positions missing in test)
NAN_PATTERNS = {
    "different pairs": ([1], [5]),
    "control only": ([1, 7], []),
    "test only": ([], [3]),
    "same pair": ([4], [4]),
    "several": ([0, 5, 9], [2, 5, 12]),
}


def make_arrays(pattern, n=N, seed=2):
    rng = np.random.default_rng(seed)
    base = rng.normal(50, 15, n)
    control = base + rng.normal(0, 1, n)
    test = base + 3 + rng.normal(0, 1, n)
    complete = np.ones(n, dtype=bool)
    nan_c, nan_t = NAN_PATTERNS[pattern]
    control[nan_c], test[nan_t] = np.nan, np.nan
    complete[nan_c], complete[nan_t] = False, False
    return control, test, complete


def assert_same_effect_size(a, b):
    for attr in ["difference", "bca_low", "bca_high", "pct_low", "pct_high",
                 "pvalue_permutation", "pvalue_wilcoxon", "pvalue_paired_students_t"]:
        np.testing.assert_allclose(getattr(a, attr), getattr(b, attr), err_msg=attr, equal_nan=True)
    np.testing.assert_array_equal(a.bootstraps, b.bootstraps)
    np.testing.assert_array_equal(a.permutations, b.permutations)


# ------------------------------------------------------------ TwoGroupsEffectSize
@pytest.mark.parametrize("effect_size", EFFECT_SIZES)
@pytest.mark.parametrize("paired", PAIRED)
@pytest.mark.parametrize("pattern", list(NAN_PATTERNS))
def test_two_groups_effect_size_uses_complete_pairs(effect_size, paired, pattern):
    control, test, complete = make_arrays(pattern)
    kw = dict(effect_size=effect_size, is_paired=paired, **KW)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        actual = TwoGroupsEffectSize(control, test, **kw)
        expected = TwoGroupsEffectSize(control[complete], test[complete], **kw)
    assert_same_effect_size(actual, expected)


@pytest.mark.parametrize("kind", ["list", "tuple", "series"])
def test_input_types_are_handled_like_arrays(kind):
    control, test, complete = make_arrays("different pairs")
    convert = {"list": list, "tuple": tuple, "series": pd.Series}[kind]
    kw = dict(effect_size="cohens_d", is_paired="baseline", **KW)
    assert_same_effect_size(TwoGroupsEffectSize(convert(control), convert(test), **kw),
                            TwoGroupsEffectSize(control[complete], test[complete], **kw))


def test_equal_length_inputs_with_different_numbers_of_missing_values_are_accepted():
    control, test, complete = make_arrays("control only")
    assert len(control) == len(test)
    assert np.isnan(control).sum() != np.isnan(test).sum()
    kw = dict(effect_size="mean_diff", is_paired="baseline", **KW)
    assert_same_effect_size(TwoGroupsEffectSize(control, test, **kw),
                            TwoGroupsEffectSize(control[complete], test[complete], **kw))


def test_paired_proportional_data_with_missing_values():
    rng = np.random.default_rng(4)
    control = rng.integers(0, 2, N).astype(float)
    test = rng.integers(0, 2, N).astype(float)
    control[2], test[8] = np.nan, np.nan
    complete = ~np.isnan(control) & ~np.isnan(test)
    kw = dict(effect_size="mean_diff", proportional=True, is_paired="baseline", **KW)
    actual = TwoGroupsEffectSize(control, test, **kw)
    expected = TwoGroupsEffectSize(control[complete], test[complete], **kw)
    np.testing.assert_array_equal(actual.bootstraps, expected.bootstraps)
    np.testing.assert_allclose(actual.difference, expected.difference)


def test_integer_arrays_are_accepted():
    control = np.array([0, 1, 1, 0, 1, 0, 1, 1, 0, 1])
    test = np.array([1, 1, 1, 0, 1, 1, 1, 1, 0, 1])
    for effect_size in ["mean_diff", "cohens_h"]:
        TwoGroupsEffectSize(control, test, effect_size, proportional=True, is_paired="baseline", **KW)
    TwoGroupsEffectSize(control, test, "cohens_d", is_paired="baseline", **KW)


# ---------------------------------------------------------------- effsize functions
@pytest.mark.parametrize("paired", PAIRED)
@pytest.mark.parametrize("pattern", list(NAN_PATTERNS))
def test_effsize_functions_use_complete_pairs(paired, pattern):
    control, test, complete = make_arrays(pattern)
    c, t = control[complete], test[complete]
    for name in ["cohens_d", "hedges_g"]:
        func = getattr(effsize, name)
        np.testing.assert_allclose(func(control, test, paired), func(c, t, paired), err_msg=name)
    for es in EFFECT_SIZES:
        np.testing.assert_allclose(effsize.two_group_difference(control, test, paired, es),
                                   effsize.two_group_difference(c, t, paired, es), err_msg=es)


# --------------------------------------------------------------- PermutationTest
@pytest.mark.parametrize("effect_size", EFFECT_SIZES)
@pytest.mark.parametrize("paired", PAIRED)
@pytest.mark.parametrize("pattern", list(NAN_PATTERNS))
def test_permutation_test_uses_complete_pairs(effect_size, paired, pattern):
    control, test, complete = make_arrays(pattern)
    kw = dict(effect_size=effect_size, is_paired=paired, permutation_count=300)
    actual = PermutationTest(control, test, **kw)
    expected = PermutationTest(control[complete], test[complete], **kw)
    np.testing.assert_array_equal(actual.permutations, expected.permutations)
    assert actual.pvalue == expected.pvalue


@pytest.mark.parametrize("effect_size", EFFECT_SIZES)
def test_permutation_test_agrees_with_two_groups_effect_size(effect_size):
    control, test, _ = make_arrays("several")
    direct = PermutationTest(control, test, effect_size, is_paired="baseline", permutation_count=300)
    via_effect_size = TwoGroupsEffectSize(control, test, effect_size, is_paired="baseline", **KW)
    np.testing.assert_array_equal(direct.permutations, via_effect_size.permutations)
    assert direct.pvalue == via_effect_size.pvalue_permutation


# ----------------------------------------------------------------------- errors
def test_unequal_lengths_are_rejected_for_paired_data():
    control, test, _ = make_arrays("different pairs")
    with pytest.raises(ValueError, match="same length"):
        TwoGroupsEffectSize(control[:-1], test, "mean_diff", is_paired="baseline", **KW)
    with pytest.raises(ValueError, match="same length"):
        PermutationTest(control[:-1], test, "mean_diff", is_paired="baseline", permutation_count=10)
    with pytest.raises(ValueError, match="same length"):
        effsize.cohens_d(control[:-1], test, "baseline")


# --------------------------------------------------------------------- unpaired
@pytest.mark.parametrize("pattern", list(NAN_PATTERNS))
def test_unpaired_missing_values_are_removed_from_each_group_separately(pattern):
    control, test, _ = make_arrays(pattern)
    c, t = control[~np.isnan(control)], test[~np.isnan(test)]
    kw = dict(effect_size="mean_diff", **KW)
    assert_same_effect_size(TwoGroupsEffectSize(control, test, **kw), TwoGroupsEffectSize(c, t, **kw))
    np.testing.assert_array_equal(PermutationTest(control, test, "mean_diff", permutation_count=300).permutations,
                                  PermutationTest(c, t, "mean_diff", permutation_count=300).permutations)
    np.testing.assert_allclose(effsize.cohens_d(control, test), effsize.cohens_d(c, t))


# ------------------------------------------------------------- agreement with load()
@pytest.mark.parametrize("pattern", ["different pairs", "control only", "test only"])
def test_load_and_low_level_api_agree(pattern):
    control, test, _ = make_arrays(pattern)
    wide = pd.DataFrame({"ID": np.arange(1, N + 1), "A": control, "B": test})   # ids already sorted
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        d = dabest.load(wide, idx=("A", "B"), paired="baseline", id_col="ID", resamples=300)
    for es in EFFECT_SIZES:
        via_load = getattr(d, es).results.iloc[0]
        low_level = TwoGroupsEffectSize(control, test, es, is_paired="baseline", resamples=300)
        np.testing.assert_array_equal(via_load["bootstraps"], low_level.bootstraps)
        np.testing.assert_allclose(via_load["difference"], low_level.difference)
