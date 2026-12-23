"""Tests des variables d'entrée et de la validation temporelle."""

import numpy as np
import pandas as pd
import pytest

from early_warning import models
from early_warning.features import INSTANT, TARGET, add_features, to_hourly


def make_measures(hours=48, turbines=(1, 2)):
    times = pd.date_range("2020-01-01", periods=6 * hours, freq="10min")
    tables = []
    for turbine in turbines:
        table = pd.DataFrame({"time": times, "turbine": turbine})
        for i, column in enumerate(INSTANT):
            table[column] = np.arange(len(times)) * (i + 1.0) * turbine
        table[TARGET] = 40.0
        table["running"], table["after_visit"], table["healthy"] = True, False, True
        tables.append(table)
    return pd.concat(tables, ignore_index=True)


def test_one_bad_measure_spoils_the_hour():
    measures = make_measures()
    measures.loc[7, ["healthy", "running"]] = False
    measures.loc[13, "after_visit"] = True
    hourly = to_hourly(measures)
    assert hourly["healthy"].iloc[:3].tolist() == [True, False, True]
    assert hourly["after_visit"].iloc[:3].tolist() == [False, False, True]


def test_features_never_use_the_future_nor_another_turbine():
    hourly = to_hourly(make_measures())
    reference, names = add_features(hourly)
    changed = hourly.copy()
    limit = pd.Timestamp("2020-01-02 06:00")
    future_or_other = (changed["time"] > limit) | (changed["turbine"] == 1)
    changed.loc[future_or_other, INSTANT] = -999.0
    result, _ = add_features(changed)
    kept = (reference["turbine"] == 2) & (reference["time"] <= limit)
    pd.testing.assert_frame_equal(reference.loc[kept, names], result.loc[kept, names])


def test_rolling_mean_needs_the_full_window():
    table, _ = add_features(to_hourly(make_measures(turbines=(1,))))
    assert table["power_24h"].isna().sum() == 23
    assert table["power_3h"].iloc[2] == pytest.approx(table["power"].iloc[:3].mean())


def test_internal_temperatures_are_not_inputs():
    _, names = add_features(to_hourly(make_measures()))
    assert TARGET not in names
    assert [n for n in names if n.startswith("temp_") and "ambient" not in n] == []


def test_validation_always_follows_training(monkeypatch):
    seen = []

    class Spy:
        def fit(self, x, y):
            self.last = x["day"].max()
            return self

        def predict(self, x):
            seen.append((self.last, x["day"].min()))
            return np.zeros(len(x))

    monkeypatch.setitem(models.MODELS, "spy", (Spy, {}))
    times = pd.date_range("2016-05-01", "2018-12-31", freq="1D")
    table = pd.DataFrame({"time": times, "day": range(len(times)), "y": 0.0})
    models.cross_validate("spy", table, ["day"], "y")
    assert len(seen) == 2
    assert all(train < valid for train, valid in seen)


@pytest.mark.parametrize("name", list(models.MODELS))
def test_every_model_can_learn(name):
    _, grid = models.MODELS[name]
    generator = np.random.default_rng(0)
    x = pd.DataFrame(generator.normal(size=(600, 3)), columns=list("abc"))
    y = 40 + 3 * x["a"]
    model = models.fit(name, {k: v[0] for k, v in grid.items()}, x, y)
    assert np.isfinite(model.predict(x)).all()
