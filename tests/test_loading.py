"""Tests du chargement sur de petites archives fabriquées."""

import zipfile

import numpy as np
import pandas as pd
import pytest

from early_warning.loading import (
    SIGNALS, TIME_TYPE, load_events, load_measures, remove_impossible_values, signal_name,
)

UNITS = {"Wind speed": "m/s", "Power": "kW", "Rotor speed": "RPM", "Generator RPM": "RPM"}


def measures_csv(rows, signals=SIGNALS):
    """Fichier de mesures ; `rows` : liste de (horodatage, valeur ou None)."""
    names = [f"{s} ({UNITS.get(s, '°C')})" for s in signals]
    lines = ["# Export", "#", "# Date and time," + ",".join(names) + ',"Power, Max (kW)"']
    for time, value in rows:
        cell = "" if value is None else str(value)
        lines.append(",".join([time] + [cell] * len(names) + ["999"]))
    return "\n".join(lines) + "\n"


def events_csv(rows):
    header = ("Timestamp start,Timestamp end,Duration,Status,Code,Message,Comment,"
              "Service contract category,IEC category")
    return "\n".join(["# Export", "#", header, *rows]) + "\n"


def write_archive(path, files):
    with zipfile.ZipFile(path, "w") as archive:
        for name, content in files.items():
            archive.writestr(name, content)
    return path


def test_signal_name_removes_only_the_unit():
    assert signal_name("Power (kW)") == "Power"
    assert signal_name("Ambient temperature (converter) (°C)") == "Ambient temperature (converter)"


def test_repeated_timestamps_are_merged(tmp_path):
    rows = [("2023-01-01 00:00:00", None), ("2023-01-01 00:00:00", 12.5),
            ("2023-01-01 00:00:00", None), ("2023-01-01 00:10:00", 13.0)]
    path = write_archive(tmp_path / "a.zip", {"Turbine_Data_Kelmarsh_1_2023.csv": measures_csv(rows)})
    measures, _ = load_measures([path])
    assert len(measures) == 2
    assert measures["power"].tolist() == [12.5, 13.0]


def test_gap_becomes_empty_rows(tmp_path):
    rows = [("2020-01-01 00:00:00", 10), ("2020-01-01 00:30:00", 11)]
    path = write_archive(tmp_path / "a.zip", {"Turbine_Data_Kelmarsh_2_2020.csv": measures_csv(rows)})
    measures, _ = load_measures([path])
    assert len(measures) == 4
    assert measures["power"].isna().tolist() == [False, True, True, False]
    assert (measures["turbine"] == 2).all()


def test_missing_signal_is_an_error(tmp_path):
    signals = [s for s in SIGNALS if s != "Power"]
    content = measures_csv([("2020-01-01 00:00:00", 10)], signals)
    path = write_archive(tmp_path / "a.zip", {"Turbine_Data_Kelmarsh_1_2020.csv": content})
    with pytest.raises(ValueError, match="power"):
        load_measures([path])


def test_impossible_values_are_removed_and_counted():
    table = pd.DataFrame({"temp_gear_oil": [55.0, 324.0, np.nan], "power": [-10.0, 2050.0, 9999.0]})
    cleaned, removed = remove_impossible_values(table)
    assert cleaned["temp_gear_oil"].isna().tolist() == [False, True, True]
    assert cleaned["power"].isna().tolist() == [False, False, True]
    assert removed.to_dict() == {"temp_gear_oil": 1, "power": 1}


def test_small_negative_speed_at_standstill_is_kept():
    table = pd.DataFrame({"generator_speed": [-0.8, -580.0, 1500.0]})
    cleaned, _ = remove_impossible_values(table)
    assert cleaned["generator_speed"].isna().tolist() == [False, True, False]


def test_events_duration_and_duplicates(tmp_path):
    long_stop = '2021-12-31 12:00:00,2022-01-01 12:00:00,24:00:00,Stop,20,Manual stop,"Bearing, ordered",,'
    instant = "2022-01-02 08:00:00,-,-,Informational,0,System OK,,,"
    first = write_archive(tmp_path / "a.zip", {"Status_Kelmarsh_1_2021.csv": events_csv([long_stop])})
    second = write_archive(tmp_path / "b.zip", {"Status_Kelmarsh_1_2022.csv": events_csv([long_stop, instant])})
    events = load_events([first, second])
    assert len(events) == 2
    assert events["hours"].iloc[0] == 24
    assert pd.isna(events["hours"].iloc[1])
    assert events["comment"].iloc[0] == "Bearing, ordered"


def test_time_precision_does_not_depend_on_the_data(tmp_path):
    # Aucun événement n'a de fin : la colonne est vide mais garde son type.
    path = write_archive(tmp_path / "a.zip", {
        "Turbine_Data_Kelmarsh_1_2020.csv": measures_csv([("2020-01-01 00:00:00", 10)]),
        "Status_Kelmarsh_1_2020.csv": events_csv(["2020-01-01 00:00:00,-,-,Stop,20,Manual stop,,,"]),
    })
    events = load_events([path])
    measures, _ = load_measures([path])
    assert {str(events["start"].dtype), str(events["end"].dtype), str(measures["time"].dtype)} == {TIME_TYPE}


def test_parquet_round_trip(tmp_path):
    pytest.importorskip("pyarrow")
    path = write_archive(tmp_path / "a.zip", {
        "Turbine_Data_Kelmarsh_1_2020.csv": measures_csv([("2020-01-01 00:00:00", 10)]),
        "Status_Kelmarsh_1_2020.csv": events_csv(["2020-01-01 00:00:00,-,-,Stop,20,Manual stop,,,"]),
    })
    for name, table in {"m": load_measures([path])[0], "e": load_events([path])}.items():
        table.to_parquet(tmp_path / f"{name}.parquet", index=False)
        pd.testing.assert_frame_equal(pd.read_parquet(tmp_path / f"{name}.parquet"), table)
