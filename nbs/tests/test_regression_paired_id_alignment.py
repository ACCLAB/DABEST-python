"""Paired data must be paired by `id_col`, not by row position.

Covers the problems described in PRs #236 (missing values break pairs) and
#237 (row order is ignored) through `dabest.load()`, for wide and long data.
"""
import warnings

import numpy as np
import pandas as pd
import pytest

import dabest
from dabest import TwoGroupsEffectSize

EFFECT_SIZES = ["mean_diff", "median_diff", "cohens_d", "hedges_g"]
COLUMNS = ["difference", "bca_low", "bca_high", "pvalue_permutation", "pvalue_wilcoxon"]
RESAMPLES = 300


def make_wide(n=14, groups=("A", "B"), ids=None, seed=0):
    rng = np.random.default_rng(seed)
    base = rng.normal(50, 15, n)
    data = {"ID": list(range(1, n + 1)) if ids is None else ids}
    for k, g in enumerate(groups):
        data[g] = base + 2.5 * k + rng.normal(0, 1, n)
    return pd.DataFrame(data)


def to_long(wide):
    return wide.melt(id_vars="ID", var_name="group", value_name="score")


def load(df, idx, paired, long):
    kw = dict(idx=idx, paired=paired, id_col="ID", resamples=RESAMPLES)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if long:
            return dabest.load(df, x="group", y="score", **kw)
        return dabest.load(df, **kw)


def assert_same_results(actual, expected):
    for es in EFFECT_SIZES:
        a, e = getattr(actual, es).results, getattr(expected, es).results
        assert len(a) == len(e)
        for col in COLUMNS:
            np.testing.assert_allclose(a[col].to_numpy(float), e[col].to_numpy(float), err_msg=f"{es}.{col}")
        for i in range(len(a)):
            np.testing.assert_array_equal(a["bootstraps"].iloc[i], e["bootstraps"].iloc[i])
            np.testing.assert_array_equal(a["permutations"].iloc[i], e["permutations"].iloc[i])


def shuffle_rows(df, seed=5):
    return df.sample(frac=1, random_state=seed).reset_index(drop=True)


def expected_wide(truth_wide, drop_ids=()):
    """Ground truth: complete pairs in sorted-id order (the canonical order used by DABEST)."""
    drop = set(drop_ids)
    ordered = pd.factorize(truth_wide["ID"], sort=True)[1]
    return truth_wide.set_index("ID").loc[[i for i in ordered if i not in drop]].reset_index()


ID_SETS = {
    "int": None,
    "str": [f"s{i}" for i in range(1, 15)],
    "numeric-like str": [str(i) for i in range(1, 15)],
    "mixed": [i if i % 2 else f"s{i}" for i in range(1, 15)],
}


# ---------------------------------------------------------------- row order (#237)
@pytest.mark.parametrize("paired", ["baseline", "sequential"])
@pytest.mark.parametrize("id_set", list(ID_SETS))
def test_row_order_of_long_data_is_irrelevant(paired, id_set):
    wide = make_wide(ids=ID_SETS[id_set])
    actual = load(shuffle_rows(to_long(wide)), ("A", "B"), paired, long=True)
    assert_same_results(actual, load(expected_wide(wide), ("A", "B"), paired, long=False))


def test_pairs_are_those_of_the_same_subject():
    wide = make_wide()
    d = load(shuffle_rows(to_long(wide)), ("A", "B"), "baseline", long=True)
    by_group = {g: v["ID"].to_numpy() for g, v in d._plot_data.groupby(d._xvar, observed=False)}
    np.testing.assert_array_equal(by_group["A"], by_group["B"])


@pytest.mark.parametrize("long", [False, True], ids=["wide", "long"])
@pytest.mark.parametrize("with_missing", [False, True], ids=["complete", "with-NaN"])
def test_output_is_identical_for_every_row_order(long, with_missing):
    """Strict reproducibility: any permutation of the rows gives bit-identical results."""
    wide = make_wide(ids=ID_SETS["mixed"])
    if with_missing:
        wide.loc[2, "A"] = np.nan
        wide.loc[9, "B"] = np.nan
    base = to_long(wide) if long else wide
    reference = load(base, ("A", "B"), "baseline", long)
    for seed in range(6):
        assert_same_results(load(shuffle_rows(base, seed), ("A", "B"), "baseline", long), reference)


# ---------------------------------------------------------- missing values (#236)
NAN_PATTERNS = {
    "different subjects, equal counts": [("A", 2), ("B", 9)],
    "one group only": [("A", 2)],
    "several": [("A", 1), ("A", 5), ("B", 5), ("B", 11)],
}


@pytest.mark.parametrize("paired", ["baseline", "sequential"])
@pytest.mark.parametrize("long", [False, True], ids=["wide", "long"])
@pytest.mark.parametrize("pattern", list(NAN_PATTERNS))
@pytest.mark.parametrize("shuffled", [False, True], ids=["ordered", "shuffled"])
def test_missing_values_drop_whole_subjects(paired, long, pattern, shuffled):
    wide = make_wide()
    with_nan = wide.copy()
    for col, row in NAN_PATTERNS[pattern]:
        with_nan.loc[row, col] = np.nan
    dropped_ids = wide.loc[sorted({row for _, row in NAN_PATTERNS[pattern]}), "ID"].tolist()

    data = to_long(with_nan) if long else with_nan
    if shuffled:
        data = shuffle_rows(data)
    with pytest.warns(UserWarning, match="without a valid value in every group"):
        actual = dabest.load(data, idx=("A", "B"), paired=paired, id_col="ID", resamples=RESAMPLES,
                             **(dict(x="group", y="score") if long else {}))
    assert_same_results(actual, load(expected_wide(wide, dropped_ids), ("A", "B"), paired, long=False))


def test_subject_missing_from_one_group_is_excluded():
    wide = make_wide()
    long = to_long(wide)
    long = long.drop(long[(long.ID == 4) & (long.group == "A")].index)  # no row at all, not even NaN
    shuffled = shuffle_rows(long)
    with pytest.warns(UserWarning, match="excluded"):
        actual = dabest.load(shuffled, x="group", y="score", idx=("A", "B"),
                             paired="baseline", id_col="ID", resamples=RESAMPLES)
    assert_same_results(actual, load(expected_wide(wide, [4]), ("A", "B"), "baseline", long=False))


# ------------------------------------------------------- scope of "complete pair"
def test_complete_case_covers_every_group_of_a_tuple():
    wide = make_wide(groups=("A", "B", "C"))
    with_nan = wide.copy()
    with_nan.loc[3, "C"] = np.nan   # subject 4 is incomplete in the (A, B, C) tuple
    actual = load(with_nan, ("A", "B", "C"), "baseline", long=False)
    assert_same_results(actual, load(wide[wide.ID != 4], ("A", "B", "C"), "baseline", long=False))


def test_missing_value_in_another_tuple_does_not_affect_this_tuple():
    wide = make_wide(groups=("A", "B", "C", "D"))
    with_nan = wide.copy()
    with_nan.loc[3, "D"] = np.nan   # only the (C, D) tuple is affected
    both = load(with_nan, (("A", "B"), ("C", "D")), "baseline", long=False)
    ab_alone = load(wide, ("A", "B"), "baseline", long=False)
    cd_complete = load(wide[wide.ID != 4], ("C", "D"), "baseline", long=False)
    for es in EFFECT_SIZES:
        res = getattr(both, es).results
        np.testing.assert_array_equal(res["bootstraps"].iloc[0], getattr(ab_alone, es).results["bootstraps"].iloc[0])
        np.testing.assert_array_equal(res["bootstraps"].iloc[1], getattr(cd_complete, es).results["bootstraps"].iloc[0])


def test_groups_outside_idx_do_not_remove_subjects():
    wide = make_wide(groups=("A", "B", "C"))
    with_nan = wide.copy()
    with_nan.loc[3, "C"] = np.nan   # group C is not analysed
    assert_same_results(load(to_long(with_nan), ("A", "B"), "baseline", long=True),
                        load(wide, ("A", "B"), "baseline", long=False))


# ------------------------------------------------- backwards compatibility / edge cases
def test_results_equal_direct_computation_on_id_sorted_arrays():
    wide = make_wide(ids=[f"mouse_{i}" for i in (10, 2, 33, 4, 5, 61, 7, 8, 9, 1, 11, 12, 13, 14)])
    d = load(wide, ("A", "B"), "baseline", long=False)
    srt = wide.sort_values("ID")          # lexicographic: 'mouse_1' < 'mouse_10' < 'mouse_11' ...
    direct = TwoGroupsEffectSize(srt["A"].to_numpy(), srt["B"].to_numpy(), effect_size="mean_diff",
                                 is_paired="baseline", resamples=RESAMPLES)
    np.testing.assert_array_equal(d.mean_diff.results["bootstraps"].iloc[0], direct.bootstraps)
    assert d.mean_diff.results["bca_low"].iloc[0] == direct.bca_low


def test_repeated_ids_are_paired_in_order_of_appearance():
    wide = make_wide(n=12, ids=[1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6])
    with pytest.warns(UserWarning, match="repeated"):
        d = dabest.load(wide, idx=("A", "B"), paired="baseline", id_col="ID", resamples=RESAMPLES)
    direct = TwoGroupsEffectSize(wide["A"].to_numpy(), wide["B"].to_numpy(), effect_size="mean_diff",
                                 is_paired="baseline", resamples=RESAMPLES)
    np.testing.assert_array_equal(d.mean_diff.results["bootstraps"].iloc[0], direct.bootstraps)


def test_missing_subject_id_is_an_error():
    wide = make_wide()
    wide["ID"] = wide["ID"].astype(float)
    wide.loc[2, "ID"] = np.nan
    with pytest.raises(ValueError, match="contains missing values"):
        dabest.load(wide, idx=("A", "B"), paired="baseline", id_col="ID")


def test_unpaired_analysis_is_untouched():
    wide = make_wide()
    wide.loc[2, "A"] = np.nan
    d = dabest.load(wide, idx=("A", "B"), resamples=RESAMPLES)
    direct = TwoGroupsEffectSize(wide["A"].to_numpy(), wide["B"].to_numpy(), effect_size="mean_diff",
                                 resamples=RESAMPLES)
    np.testing.assert_array_equal(d.mean_diff.results["bootstraps"].iloc[0], direct.bootstraps)


# -------------------------- ids that do not identify subjects across groups (legacy data)
def disjoint_id_long(n=12, seed=3):
    """Group A has ids 1..n, group B has ids 101..n+100: pairing can only be positional."""
    rng = np.random.default_rng(seed)
    a = rng.normal(10, 3, n)
    b = a + 1.5 + rng.normal(0, 0.5, n)
    long = pd.DataFrame({"ID": list(range(1, n + 1)) + list(range(101, n + 101)),
                         "group": ["A"] * n + ["B"] * n, "score": np.r_[a, b]})
    return long, a, b


def test_groups_without_common_ids_are_paired_by_row_position():
    long, a, b = disjoint_id_long()
    with pytest.warns(UserWarning, match="paired by row position"):
        d = dabest.load(long, x="group", y="score", idx=("A", "B"), paired="baseline",
                        id_col="ID", resamples=RESAMPLES)
    direct = TwoGroupsEffectSize(a, b, effect_size="mean_diff", is_paired="baseline", resamples=RESAMPLES)
    np.testing.assert_array_equal(d.mean_diff.results["bootstraps"].iloc[0], direct.bootstraps)


def test_row_position_pairing_still_drops_incomplete_pairs():
    long, a, b = disjoint_id_long()
    long.loc[long.index[2], "score"] = np.nan          # A, position 2
    long.loc[long.index[12 + 7], "score"] = np.nan     # B, position 7
    keep = np.ones(12, dtype=bool)
    keep[[2, 7]] = False
    with pytest.warns(UserWarning, match="row positions"):
        d = dabest.load(long, x="group", y="score", idx=("A", "B"), paired="baseline",
                        id_col="ID", resamples=RESAMPLES)
    direct = TwoGroupsEffectSize(a[keep], b[keep], effect_size="mean_diff", is_paired="baseline", resamples=RESAMPLES)
    np.testing.assert_array_equal(d.mean_diff.results["bootstraps"].iloc[0], direct.bootstraps)


def test_groups_without_common_ids_and_different_sizes_cannot_be_paired():
    long, _, _ = disjoint_id_long()
    long = long.drop(long.index[3])
    with pytest.raises(ValueError, match="cannot be paired"):
        dabest.load(long, x="group", y="score", idx=("A", "B"), paired="baseline", id_col="ID")
