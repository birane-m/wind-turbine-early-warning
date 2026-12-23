"""Tests de la détection non supervisée."""

import numpy as np
import pandas as pd
import pytest

from early_warning.reconstruction import TurbineScaler, reconstruction_errors

SIGNALS = ["load", "bearing", "oil", "stator"]


def make_hourly(faulty=False):
    """Trois températures qui suivent la charge ; panne possible après 2019."""
    generator = np.random.default_rng(0)
    times = pd.date_range("2018-06-01", "2019-06-01", freq="1h")
    tables = []
    for turbine in (1, 2):
        load = generator.normal(size=len(times))
        table = pd.DataFrame({"time": times, "turbine": turbine, "load": load})
        for i, name in enumerate(SIGNALS[1:], start=1):
            table[name] = 40 + 10 * turbine + i * load + generator.normal(0, 0.1, len(times))
        table["running"], table["after_visit"], table["healthy"] = True, False, True
        tables.append(table)
    hourly = pd.concat(tables, ignore_index=True)
    if faulty:
        hourly.loc[(hourly["turbine"] == 1) & (hourly["time"] >= "2019-03-01"), "bearing"] += 5
    return hourly


def test_scaler_is_learned_per_turbine_on_training_data():
    hourly = make_hourly()
    scaler = TurbineScaler().fit(hourly, SIGNALS)
    scaled = pd.DataFrame(scaler.transform(hourly)).groupby(hourly["turbine"].to_numpy())
    assert np.allclose(scaled.mean(), 0) and np.allclose(scaled.std(), 1)


@pytest.mark.parametrize("name", ["pca", "autoencoder"])
def test_fault_raises_both_errors(name):
    errors, _ = reconstruction_errors(make_hourly(faulty=True), SIGNALS, "bearing", "2019-01-01")
    fault = (errors["turbine"] == 1) & (errors["time"] >= "2019-03-01")
    for column in (f"{name}_all", f"{name}_bearing"):
        assert errors.loc[fault, column].median() > 3 * errors.loc[~fault, column].abs().median()


def test_data_after_training_does_not_change_the_model():
    healthy, _ = reconstruction_errors(make_hourly(), SIGNALS, "bearing", "2019-01-01")
    faulty, _ = reconstruction_errors(make_hourly(faulty=True), SIGNALS, "bearing", "2019-01-01")
    before = healthy["time"] < "2019-03-01"
    pd.testing.assert_frame_equal(healthy[before], faulty[before])
