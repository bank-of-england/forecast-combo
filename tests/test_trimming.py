import forecast_evaluation as fe
import numpy as np
import pandas as pd
import pytest

import forecast_combo.forecast_combo as forecast_combo_module
from forecast_combo import ComboSpec, ForecastCombo, TrimSpec
from forecast_combo.combinations import trim_by_mse


def test_trim_spec_defaults():
    spec = TrimSpec()

    assert (spec.min_models_keep, spec.keep_pct) == (1, 0.5)
    assert hash(spec) == hash(TrimSpec())
    with pytest.raises(AttributeError):
        spec.keep_pct = 0.9


@pytest.mark.parametrize(
    "min_models_keep, keep_pct, n_models, expected",
    [
        (1, 0.5, 1, 1),
        (1, 0.5, 2, 1),
        (1, 0.5, 3, 2),
        (1, 0.5, 4, 2),
        (1, 0.5, 5, 3),
        (3, 0.5, 4, 3),
        (3, 0.25, 10, 3),
        (2, 1.0, 5, 5),
        (4, 0.5, 3, 3),
    ],
)
def test_trim_spec_n_keep(min_models_keep, keep_pct, n_models, expected):
    assert TrimSpec(min_models_keep, keep_pct).n_keep(n_models) == expected


@pytest.mark.parametrize(
    "kwargs, error, match",
    [
        ({"min_models_keep": True}, TypeError, "min_models_keep must be an integer"),
        ({"min_models_keep": 1.5}, TypeError, "min_models_keep must be an integer"),
        ({"min_models_keep": 0}, ValueError, "at least 1"),
        ({"keep_pct": True}, TypeError, "keep_pct must be a number"),
        ({"keep_pct": "half"}, TypeError, "keep_pct must be a number"),
        ({"keep_pct": 0}, ValueError, r"\(0, 1\]"),
        ({"keep_pct": 1.1}, ValueError, r"\(0, 1\]"),
    ],
)
def test_trim_spec_rejects_invalid_values(kwargs, error, match):
    with pytest.raises(error, match=match):
        TrimSpec(**kwargs)


def test_trim_by_mse_keeps_lowest_mse_models():
    y = np.zeros(4)
    X = np.column_stack([np.full(4, 3.0), np.full(4, 1.0), np.full(4, 2.0), np.full(4, 0.5), np.full(4, 4.0)])

    kept, mse, rank = trim_by_mse(X, y, TrimSpec())

    assert set(np.flatnonzero(kept)) == {1, 2, 3}
    assert rank.tolist() == [4, 2, 3, 1, 5]
    np.testing.assert_allclose(mse, [9, 1, 4, 0.25, 16])


def test_trim_by_mse_uses_custom_spec():
    X = np.column_stack([np.full(4, 3.0), np.full(4, 1.0), np.full(4, 2.0), np.full(4, 4.0)])

    kept, _, _ = trim_by_mse(X, np.zeros(4), TrimSpec(min_models_keep=3, keep_pct=0.25))

    assert set(np.flatnonzero(kept)) == {0, 1, 2}


def test_trim_by_mse_breaks_ties_by_column_order():
    kept, _, rank = trim_by_mse(np.ones((3, 2)), np.zeros(3), TrimSpec())

    assert kept.tolist() == [True, False]
    assert rank.tolist() == [1, 2]


def test_trim_by_mse_respects_window_and_discount():
    # Model 0 was bad early and good recently; model 1 the reverse.
    y = np.zeros(4)
    X = np.array([[5.0, 0.0], [5.0, 0.0], [0.0, 5.0], [0.0, 5.0]])
    spec = TrimSpec()

    assert trim_by_mse(X, y, spec)[2].tolist() == [1, 2]
    assert trim_by_mse(X, y, spec, window_size=2)[0].tolist() == [True, False]
    assert trim_by_mse(X, y, spec, discount_param=0.1)[0].tolist() == [True, False]


def _merged_data(offsets):
    """Quarterly data where source ``s`` forecasts the outturn plus ``offsets[s]``."""
    dates = pd.date_range("2020-03-31", periods=6, freq="QE")
    rows = []
    for index, date in enumerate(dates, start=1):
        for source, offset in offsets.items():
            rows.append(
                {
                    "date": date,
                    "variable": "x",
                    "vintage_date_forecast": date,
                    "horizon": 0,
                    "unique_id": source,
                    "value_forecast": float(index) + offset,
                    "vintage_date_outturn": pd.NaT,
                    "outturn_target_minus_vintage": -1,
                    "value_outturn": float(index),
                }
            )
    return pd.DataFrame(rows), dates


def _run_loop(offsets, **overrides):
    merged, dates = _merged_data(offsets)
    return forecast_combo_module._estimation_loop(
        merged_data=merged,
        training_vintages=np.array([dates[-1]]),
        freq="Q",
        k=0,
        metric="levels",
        period_filter=None,
        sources=list(offsets),
        methods=["average"],
        window_size=None,
        discount_param=1.0,
        print_warning=False,
        **overrides,
    )


def test_estimation_loop_trims_to_best_half():
    weights, _, trimming = _run_loop({"a": 3.0, "b": 0.1, "c": 1.0}, trim=TrimSpec())

    assert {row["model"] for row in weights} == {"b", "c"}
    assert {row["model"]: row["kept"] for row in trimming} == {"a": False, "b": True, "c": True}
    assert {row["model"]: row["rank"] for row in trimming} == {"a": 3, "b": 1, "c": 2}


def test_estimation_loop_respects_min_models_keep():
    weights, _, _ = _run_loop({"a": 3.0, "b": 0.1, "c": 1.0, "d": 2.0}, trim=TrimSpec(min_models_keep=3))

    assert {row["model"] for row in weights} == {"b", "c", "d"}


def test_estimation_loop_does_not_trim_by_default():
    weights, _, trimming = _run_loop({"a": 3.0, "b": 0.1})

    assert {row["model"] for row in weights} == {"a", "b"}
    assert trimming == []


@pytest.fixture
def combo_with_benchmark():
    dates = pd.date_range("2020-03-31", periods=4, freq="QE")
    outturns = pd.DataFrame(
        {"date": dates, "variable": "x", "frequency": "Q", "metric": "levels", "value": [1, 2, 3, 4]}
    )
    forecasts = pd.concat(
        [
            outturns.assign(source=name, vintage_date=dates, forecast_horizon=0, value=outturns["value"] + bias)
            for name, bias in [("a", 2.0), ("b", 4.0), ("benchmark", 0.0)]
        ],
        ignore_index=True,
    )
    data = fe.ForecastData(
        outturns_data=outturns.assign(vintage_date=dates + pd.offsets.QuarterEnd()), forecasts_data=forecasts
    )
    return ForecastCombo(data)


def test_fit_trims_a_list_of_names(combo_with_benchmark):
    combo = combo_with_benchmark
    options = dict(sources=["a", "b"], variables=["x"], metric="levels", automatic_labelling=True)
    combo.fit(**options)
    combo.fit(**options, trim=TrimSpec())

    forecasts = combo.forecast_data.forecasts
    latest = forecasts[forecasts["vintage_date"] == forecasts["vintage_date"].max()]
    values = latest.loc[(latest["source"] == "average") & (latest["metric"] == "levels"), "value"]
    assert sorted(values) == [6.0, 7.0]
    audit = combo.trimming[combo.trimming["vintage_date"] == combo.trimming["vintage_date"].max()]
    assert audit.set_index("model")["kept"].to_dict() == {"a": True, "b": False}


@pytest.mark.parametrize("form", ["nested", "mixed-list", "legacy-ordered"])
def test_parent_can_trim_a_child_combination_as_one_source(combo_with_benchmark, form):
    combo = combo_with_benchmark
    child = ComboSpec("child", ["a", "b"], metric="levels")
    sources = ["child" if form == "legacy-ordered" else child, "benchmark"]
    parent = ComboSpec("parent", sources, metric="levels", trim=TrimSpec())

    if form == "legacy-ordered":
        with pytest.warns(DeprecationWarning, match="fit_hierarchical"):
            combo.fit_hierarchical([child, parent], variables=["x"])
    elif form == "mixed-list":
        combo.fit(sources=sources, variables=["x"], metric="levels", label="parent", trim=TrimSpec())
    else:
        combo.fit(sources=parent, variables=["x"], trim=TrimSpec(keep_pct=1.0))

    forecasts = combo.forecast_data.forecasts
    last_vintage = forecasts["vintage_date"].max()
    latest = forecasts[(forecasts["vintage_date"] == last_vintage) & (forecasts["metric"] == "levels")].set_index(
        "source"
    )
    audit = combo.trimming[combo.trimming["vintage_date"] == last_vintage].set_index("model")
    assert set(combo.trimming["combo_label"]) == {"parent"}
    assert audit["kept"].to_dict() == {latest.at["child", "unique_id"]: False, "benchmark": True}
    assert latest.at["child", "value"] == 7.0
    assert latest.at["parent", "value"] == 4.0


@pytest.mark.parametrize("value", [True, "yes", 0.5])
def test_combo_spec_rejects_non_trim_spec(value):
    with pytest.raises(TypeError, match="trim must be a TrimSpec or None"):
        ComboSpec("x", ["a"], trim=value)


def test_hierarchical_fit_with_trimming_records_and_prints(fer_data, capsys):
    sources = ["mpr", "baseline ar(p) model", "bvar unconditional"]
    leaf = ComboSpec("leaf", sources, method="mse", trim=TrimSpec(), print_warning=False)
    root = ComboSpec("root", [leaf, "compass conditional"], method="average", print_warning=False)
    combo = ForecastCombo(fer_data)

    combo.fit(sources=root, variables=["gdpkp"], training_start="2022-01-01")

    trimming = combo.trimming
    assert not trimming.empty
    assert set(trimming["combo_label"]) == {"leaf"}
    per_vintage = trimming.dropna(subset=["mse"]).groupby(["vintage_date", "horizon"])["kept"].agg(["sum", "count"])
    assert not per_vintage.empty
    assert (per_vintage["sum"] == per_vintage["count"].map(TrimSpec().n_keep)).all()

    leaf_weights = combo.weights[combo.weights["combo_label"] == "leaf"]
    assert len(leaf_weights) == int(trimming["kept"].sum())

    output = capsys.readouterr().out
    assert "Trimming for 'leaf'" in output
    assert "kept=" in output and "trimmed=" in output
