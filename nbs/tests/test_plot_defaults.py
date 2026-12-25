import pandas as pd
import pytest

from dabest._api import load
from dabest import misc_tools


@pytest.fixture(scope="module")
def dabest_obj():
    df = pd.DataFrame(
        {
            "control": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            "test": [2.0, 3.0, 5.0, 7.0, 8.0, 10.0],
        }
    )
    return load(df, idx=("control", "test"), resamples=100)


class _Captured(Exception):
    pass


def _capture_plot_params(monkeypatch, effect_obj, **plot_kwargs):
    captured = {}

    def spy(effectsize_df, plot_kwargs, *args, **kwargs):
        captured.update(plot_kwargs)
        raise _Captured

    monkeypatch.setattr(misc_tools, "get_params", spy)
    with pytest.raises(_Captured):
        effect_obj.plot(**plot_kwargs)
    return captured


@pytest.mark.parametrize(
    "effect_name, expected_group_summaries, expected_raw_bars",
    [
        ("median_diff", "median_quartiles", False),
        ("hodges_lehmann", "median_quartiles", False),
        ("cliffs_delta", "median_quartiles", False),
        ("mean_diff", "mean_sd", True),
        ("cohens_d", "mean_sd", True),
        ("hedges_g", "mean_sd", True),
    ],
)
def test_plot_defaults_are_effect_size_aware(
    monkeypatch,
    dabest_obj,
    effect_name,
    expected_group_summaries,
    expected_raw_bars,
):
    effect_obj = getattr(dabest_obj, effect_name)
    captured = _capture_plot_params(monkeypatch, effect_obj)

    assert captured["group_summaries"] == expected_group_summaries
    assert captured["raw_bars"] is expected_raw_bars


def test_plot_defaults_can_be_overridden(monkeypatch, dabest_obj):
    captured = _capture_plot_params(
        monkeypatch,
        dabest_obj.median_diff,
        group_summaries="mean_sd",
        raw_bars=True,
    )

    assert captured["group_summaries"] == "mean_sd"
    assert captured["raw_bars"] is True


def test_plot_defaults_can_disable_summaries(monkeypatch, dabest_obj):
    captured = _capture_plot_params(
        monkeypatch,
        dabest_obj.hodges_lehmann,
        group_summaries=None,
        raw_bars=False,
    )

    assert captured["group_summaries"] is None
    assert captured["raw_bars"] is False
