import itertools

import numpy as np
import pandas as pd
import pytest

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from dabest import PermutationTest, TwoGroupsEffectSize
from dabest._api import load
from dabest._stats_tools import effsize
from dabest.forest_plot import forest_plot
from dabest.multi import MultiContrast
from data.mocked_data_test_06 import df_test as delta2_df


def reference_unpaired(control, test):
    """Brute-force definition: median of all test - control differences."""
    differences = [float(t) - float(c) for c in control for t in test]
    return float(np.median(differences))


def reference_paired(control, test):
    """Brute-force definition: median of all Walsh averages, including i == j."""
    differences = np.asarray(test, dtype=float) - np.asarray(control, dtype=float)
    walsh_averages = [
        0.5 * (differences[i] + differences[j])
        for i in range(len(differences))
        for j in range(i, len(differences))
    ]
    return float(np.median(walsh_averages))


@pytest.fixture(scope="module")
def unpaired_dabest():
    df = pd.DataFrame(
        {
            "control": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            "test": [3.0, 5.0, 6.0, 8.0, 10.0, 11.0],
        }
    )
    return load(df, idx=("control", "test"), resamples=100)


@pytest.fixture(scope="module")
def paired_dabest():
    df = pd.DataFrame(
        {
            "ID": range(6),
            "pre": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            "post": [2.0, 4.0, 6.0, 8.0, 10.0, 12.0],
        }
    )
    return load(df, idx=("pre", "post"), paired="baseline", id_col="ID", resamples=100)


def test_unpaired_exact_value_and_dispatch():
    assert effsize.hodges_lehmann([1, 2, 3], [4, 5, 6]) == pytest.approx(3.0)
    assert effsize.two_group_difference(
        [1, 2, 3], [4, 5, 6], is_paired=None, effect_size="hodges_lehmann"
    ) == pytest.approx(3.0)


def test_paired_exact_value_and_dispatch():
    control = [10, 10, 10]
    test = [11, 12, 110]

    # Paired differences are [1, 2, 100]; the Walsh average median is 26.25.
    assert effsize.hodges_lehmann(control, test, is_paired="baseline") == pytest.approx(
        26.25
    )
    assert effsize.two_group_difference(
        control, test, is_paired="baseline", effect_size="hodges_lehmann"
    ) == pytest.approx(26.25)

    # The unpaired estimator on the same data is 2.0, so the two definitions
    # are genuinely different.
    assert effsize.hodges_lehmann(control, test) == pytest.approx(2.0)

    # n == 1: the estimator is the single paired difference.
    assert effsize.hodges_lehmann([1], [4], is_paired="baseline") == pytest.approx(3.0)

    # n == 2: Walsh averages are d1, (d1 + d2) / 2, d2.
    assert effsize.hodges_lehmann([0, 0], [1, 5], is_paired="baseline") == pytest.approx(
        3.0
    )

    # n == 1 for both designs.
    assert effsize.hodges_lehmann([1], [4]) == pytest.approx(3.0)


def test_even_number_of_differences_uses_midpoint_average():
    # Differences are [1, 2, 3, 4]; median is (2 + 3) / 2.
    assert effsize.hodges_lehmann([0], [1, 2, 3, 4]) == pytest.approx(2.5)


def test_nan_and_error_handling():
    control = [1.0, np.nan, 3.0]
    test = [4.0, 5.0, np.nan]

    assert effsize.hodges_lehmann(control, test) == pytest.approx(
        reference_unpaired([1.0, 3.0], [4.0, 5.0])
    )
    assert effsize.hodges_lehmann(
        control, test, is_paired="baseline"
    ) == pytest.approx(3.0)

    with pytest.raises(ValueError, match="same length"):
        effsize.hodges_lehmann([1, 2], [1, 2, 3], is_paired="baseline")

    with pytest.raises(ValueError, match="undefined for empty"):
        effsize.hodges_lehmann([np.nan], [1.0])

    with pytest.raises(ValueError, match="undefined for empty"):
        effsize.hodges_lehmann([1.0], [np.nan])

    with pytest.raises(ValueError, match="one-dimensional"):
        effsize.hodges_lehmann([[1, 2]], [[3, 4]])


@pytest.mark.parametrize("paired_design", ["baseline", "sequential"])
def test_estimator_properties(paired_design):
    rng = np.random.default_rng(12345)
    control = rng.normal(size=25)
    test = rng.normal(loc=0.75, size=25)

    # Equivariance under location shifts and positive scaling.
    assert effsize.hodges_lehmann(control + 5, test + 7) == pytest.approx(
        effsize.hodges_lehmann(control, test) + 2
    )
    assert effsize.hodges_lehmann(2 * control, 2 * test) == pytest.approx(
        2 * effsize.hodges_lehmann(control, test)
    )

    # Antisymmetry.
    assert effsize.hodges_lehmann(control, test) == pytest.approx(
        -effsize.hodges_lehmann(test, control)
    )
    assert effsize.hodges_lehmann(
        control, test, is_paired=paired_design
    ) == pytest.approx(-effsize.hodges_lehmann(test, control, is_paired=paired_design))

    # A sample compared with itself has a zero unpaired estimator.
    assert effsize.hodges_lehmann(control, control) == pytest.approx(0.0)

    # The paired estimator lies within the observed paired differences.
    differences = test - control
    paired_estimate = effsize.hodges_lehmann(
        control, test, is_paired=paired_design
    )
    assert differences.min() <= paired_estimate <= differences.max()


def test_estimator_matches_brute_force_reference():
    rng = np.random.default_rng(42)
    control = rng.normal(size=11)
    test = rng.normal(loc=1.5, size=8)

    assert effsize.hodges_lehmann(control, test) == pytest.approx(
        reference_unpaired(control, test)
    )

    paired_control = rng.normal(size=9)
    paired_test = paired_control + rng.normal(loc=0.5, size=9)
    assert effsize.hodges_lehmann(
        paired_control, paired_test, is_paired="baseline"
    ) == pytest.approx(reference_paired(paired_control, paired_test))


def test_hle_differs_from_median_difference_for_asymmetric_data():
    control = [0, 0, 0, 100]
    test = [1, 2, 3, 4]

    hle = effsize.hodges_lehmann(control, test)
    median_difference = np.median(test) - np.median(control)

    assert hle == pytest.approx(2.0)
    assert median_difference == pytest.approx(2.5)
    assert hle != pytest.approx(median_difference)


def test_two_groups_effect_size_unpaired():
    rng = np.random.default_rng(7)
    control = rng.normal(size=20)
    test = rng.normal(loc=0.5, size=20)

    es = TwoGroupsEffectSize(
        control,
        test,
        "hodges_lehmann",
        is_paired=None,
        resamples=200,
        permutation_count=200,
    )

    assert es.difference == pytest.approx(effsize.hodges_lehmann(control, test))
    assert es.effect_size == "Hodges-Lehmann difference"
    assert es.bootstraps.shape == (200,)
    assert es.permutations.shape == (200,)
    assert np.isfinite(es.pvalue_mann_whitney)
    assert np.isfinite(es.pvalue_permutation)
    assert 0 <= es.pvalue_permutation <= 1
    assert es.bca_low <= es.difference <= es.bca_high
    assert es.pct_low <= es.difference <= es.pct_high

    # The Mann-Whitney U test is the companion test; unpaired mean-based
    # tests are not reported for this effect size.
    assert np.isnan(es.pvalue_welch)
    assert np.isnan(es.pvalue_students_t)


def test_two_groups_effect_size_paired():
    rng = np.random.default_rng(11)
    control = rng.normal(size=20)
    test = control + rng.normal(loc=0.5, size=20)

    es = TwoGroupsEffectSize(
        control,
        test,
        "hodges_lehmann",
        is_paired="baseline",
        resamples=200,
        permutation_count=200,
    )

    assert es.difference == pytest.approx(
        effsize.hodges_lehmann(control, test, is_paired="baseline")
    )
    assert np.isfinite(es.pvalue_wilcoxon)
    assert np.isfinite(es.pvalue_permutation)
    assert es.bca_low <= es.difference <= es.bca_high
    assert es.pct_low <= es.difference <= es.pct_high

    # The paired Student's t-test is not reported for the non-parametric
    # Hodges-Lehmann estimator.
    assert np.isnan(es.pvalue_paired_students_t)


def test_paired_hle_permutation_uses_paired_statistic(monkeypatch):
    control = np.array([0.0, 0.0, 0.0, 0.0])
    test = np.array([1.0, 2.0, 3.0, 4.0])
    calls = []
    original = effsize.two_group_difference

    def spy(control, test, is_paired=None, effect_size="mean_diff"):
        calls.append(is_paired)
        return original(control, test, is_paired, effect_size)

    monkeypatch.setattr(effsize, "two_group_difference", spy)

    PermutationTest(
        control,
        test,
        "hodges_lehmann",
        is_paired="baseline",
        permutation_count=4,
        random_seed=12345,
    )

    # One observed statistic plus four permuted statistics; every one must
    # be computed with the paired estimator.
    assert len(calls) == 5
    assert all(calls)


def test_paired_permutations_are_valid_walsh_medians():
    control = np.array([0.0, 0.0, 0.0, 0.0])
    test = np.array([1.0, 2.0, 3.0, 4.0])
    differences = test - control

    possible = set()
    for signs in itertools.product([-1, 1], repeat=len(differences)):
        signed = differences * np.array(signs)
        possible.add(
            round(
                reference_paired(np.zeros_like(signed), signed),
                10,
            )
        )

    perm_test = PermutationTest(
        control,
        test,
        "hodges_lehmann",
        is_paired="baseline",
        permutation_count=300,
        random_seed=12345,
    )

    assert set(np.round(perm_test.permutations, 10)).issubset(possible)


def test_dataframe_access_and_results(unpaired_dabest):
    hle = unpaired_dabest.hodges_lehmann
    results = hle.results

    assert hle.effect_size == "hodges_lehmann"
    assert len(results) == 1
    assert results.loc[0, "effect_size"] == "Hodges-Lehmann difference"
    assert results.loc[0, "difference"] == pytest.approx(
        effsize.hodges_lehmann(
            unpaired_dabest._plot_data.loc[
                unpaired_dabest._plot_data["group"] == "control", "Value"
            ],
            unpaired_dabest._plot_data.loc[
                unpaired_dabest._plot_data["group"] == "test", "Value"
            ],
        )
    )
    assert "pvalue_mann_whitney" in results.columns
    assert "pvalue_welch" not in results.columns


def test_dataframe_paired_and_sequential(paired_dabest):
    hle = paired_dabest.hodges_lehmann
    results = hle.results
    assert results.loc[0, "difference"] == pytest.approx(3.5)
    assert "pvalue_wilcoxon" in results.columns
    assert "pvalue_paired_students_t" not in results.columns

    df = pd.DataFrame(
        {
            "ID": range(5),
            "first": [1.0, 2.0, 3.0, 4.0, 5.0],
            "second": [2.0, 4.0, 6.0, 8.0, 10.0],
            "third": [3.0, 6.0, 9.0, 12.0, 15.0],
        }
    )
    sequential = load(
        df,
        idx=("first", "second", "third"),
        paired="sequential",
        id_col="ID",
        resamples=100,
    ).hodges_lehmann.results

    assert sequential["difference"].to_list() == pytest.approx([3.0, 3.0])


def test_proportional_is_rejected():
    df = pd.DataFrame(
        {
            "control": [0, 0, 1, 1, 0, 1],
            "test": [1, 1, 1, 0, 1, 0],
        }
    )
    dabest_obj = load(
        df, idx=("control", "test"), proportional=True, resamples=100
    )

    with pytest.raises(ValueError, match="is_proportional"):
        dabest_obj.hodges_lehmann.results


def test_mini_meta_and_delta2_report_not_supported():
    df_mini_meta = pd.DataFrame(
        {
            "Rep1_Yes": [1.0, 2.0, 3.0, 4.0],
            "Rep1_No": [2.0, 3.0, 4.0, 5.0],
            "Rep2_Yes": [3.0, 4.0, 5.0, 6.0],
            "Rep2_No": [4.0, 5.0, 6.0, 7.0],
        }
    )
    mini = load(
        df_mini_meta,
        idx=(("Rep1_Yes", "Rep1_No"), ("Rep2_Yes", "Rep2_No")),
        mini_meta=True,
        resamples=50,
    )
    message = mini.hodges_lehmann.mini_meta
    assert isinstance(message, str)
    assert "not supported" in message.lower()

    delta2 = load(
        delta2_df,
        x=["Time", "Drug"],
        y="Heart Rate",
        delta2=True,
        experiment="Experiment",
        resamples=50,
    )
    message = delta2.hodges_lehmann.delta_delta
    assert isinstance(message, str)
    assert "not supported" in message.lower()


def test_plotting_gardner_altman(unpaired_dabest):
    fig = unpaired_dabest.hodges_lehmann.plot()
    try:
        assert len(fig.axes) == 2
        assert fig.axes[1].get_ylabel() == "Hodges-Lehmann difference"

        plot_data = unpaired_dabest._plot_data
        control_median = plot_data.loc[
            plot_data["group"] == "control", "Value"
        ].median()
        hle = unpaired_dabest.hodges_lehmann.results["difference"].iloc[0]

        raw_axes, contrast_axes = fig.axes
        # Zero on the contrast axis is aligned with the control median.
        assert np.allclose(
            np.array(raw_axes.get_ylim()) - np.array(contrast_axes.get_ylim()),
            control_median,
        )

        # The raw-axis effect line is drawn at control median + HLE.
        horizontal_ys = []
        for collection in raw_axes.collections:
            segments = getattr(collection, "get_segments", lambda: [])()
            for segment in segments:
                ys = np.asarray(segment)[:, 1]
                if np.allclose(ys, ys[0]):
                    horizontal_ys.append(float(ys[0]))
        assert any(np.isclose(y, control_median) for y in horizontal_ys)
        assert any(np.isclose(y, control_median + hle) for y in horizontal_ys)
    finally:
        plt.close(fig)


def test_plotting_cumming_and_percentile_ci(unpaired_dabest):
    fig = unpaired_dabest.hodges_lehmann.plot(
        float_contrast=False, ci_type="pct"
    )
    try:
        assert len(fig.axes) == 2
        assert fig.axes[1].get_ylabel() == "Hodges-Lehmann difference"
    finally:
        plt.close(fig)


def test_plotting_paired_slopegraph(paired_dabest):
    fig = paired_dabest.hodges_lehmann.plot(
        show_pairs=True, group_summaries="median_quartiles"
    )
    try:
        assert len(fig.axes) == 2
        assert fig.axes[1].get_ylabel() == "Paired\nHodges-Lehmann difference"
    finally:
        plt.close(fig)


def test_multi_and_forest_plot_accept_hle(unpaired_dabest):
    multi = MultiContrast([unpaired_dabest], effect_size="hodges_lehmann")
    assert multi.effect_size == "hodges_lehmann"

    fig = forest_plot([unpaired_dabest], effect_size="hodges_lehmann")
    try:
        assert fig is not None
        assert fig.axes[0].get_ylabel() == "Hodges-Lehmann difference"
    finally:
        plt.close(fig)
