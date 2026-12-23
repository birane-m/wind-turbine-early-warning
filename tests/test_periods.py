"""Tests des périodes : visites, arrêts récents et remplacements."""

import pandas as pd
import pytest

from early_warning.farms import FARMS
from early_warning.periods import find_visits, inside, label_periods, load_replacements

NO_REPLACEMENT = load_replacements().iloc[:0]


def make_events(rows):
    """`rows` : liste de (éolienne, début, fin, code)."""
    events = pd.DataFrame(rows, columns=["turbine", "start", "end", "code"])
    events["start"] = pd.to_datetime(events["start"])
    events["end"] = pd.to_datetime(events["end"])
    events["hours"] = (events["end"] - events["start"]).dt.total_seconds() / 3600
    events["status"] = "Stop"
    return events


def make_measures(start, end, turbine=1, power=1000.0):
    times = pd.date_range(start, end, freq="10min")
    return pd.DataFrame({"time": times, "turbine": turbine, "power": power})


def at(table, column, time):
    return bool(table.set_index("time")[column].loc[pd.Timestamp(time)])


def test_inside_handles_overlapping_intervals():
    times = pd.date_range("2020-01-01", periods=6, freq="1h")
    starts = pd.to_datetime(["2020-01-01 01:00", "2020-01-01 02:00"])
    ends = pd.to_datetime(["2020-01-01 03:00", "2020-01-01 02:30"])
    assert inside(times, starts, ends).tolist() == [False, True, True, True, False, False]


def test_close_interventions_form_one_visit():
    events = make_events([
        (1, "2020-01-01 08:00", "2020-01-01 11:00", 20),
        (1, "2020-01-02 08:00", "2020-01-02 10:00", 25),
        (1, "2020-02-01 08:00", "2020-02-01 09:00", 20),
        (1, "2020-02-01 08:00", "2020-02-01 20:00", 3500),  # coupure réseau, pas une visite
    ])
    visits = find_visits(events)
    assert visits["hours"].tolist() == [5, 1]
    assert visits["end"].iloc[0] == pd.Timestamp("2020-01-02 10:00")


def test_visit_ending_before_its_start_lasts_zero_hours():
    visits = find_visits(make_events([(2, "2016-10-10 13:43", "2016-10-10 13:07", 20)]))
    assert visits["hours"].tolist() == [0]


def test_only_long_visits_are_masked():
    events = make_events([
        (1, "2020-01-01 08:00", "2020-01-01 13:00", 20),   # 5 h
        (1, "2020-02-01 08:00", "2020-02-01 09:00", 20),   # 1 h
    ])
    table = label_periods(make_measures("2020-01-01", "2020-02-10"), events, NO_REPLACEMENT)
    assert at(table, "after_visit", "2020-01-06 12:00")
    assert not at(table, "after_visit", "2020-01-06 14:00")
    assert not at(table, "after_visit", "2020-02-01 10:00")


def test_running_excludes_low_power_and_recent_stops():
    measures = make_measures("2020-01-01", "2020-01-02")
    measures.loc[0, "power"] = 10.0
    events = make_events([(1, "2020-01-01 08:00", "2020-01-01 09:00", 3500),
                          (2, "2020-01-01 15:00", "2020-01-01 16:00", 3500)])
    table = label_periods(measures, events, NO_REPLACEMENT)
    assert not at(table, "running", "2020-01-01 00:00")
    assert not at(table, "running", "2020-01-01 11:50")
    assert at(table, "running", "2020-01-01 12:10")
    assert at(table, "running", "2020-01-01 15:30")  # arrêt d'une autre éolienne


def test_months_before_a_replacement_are_not_healthy():
    replacements = load_replacements()
    table = label_periods(make_measures("2022-01-01", "2022-07-01"), make_events([]), replacements)
    assert at(table, "healthy", "2022-03-01")
    assert not at(table, "healthy", "2022-05-01")
    assert at(table, "running", "2022-05-01")
    assert at(table, "healthy", "2022-06-25")


@pytest.mark.parametrize("farm", FARMS.values(), ids=lambda farm: farm.name)
def test_reference_file_is_consistent(farm):
    replacements = load_replacements(farm.replacements)
    assert replacements["turbine"].is_unique
    assert (replacements["back_in_service"] > replacements["stop"]).all()
    assert set(replacements["kind"]) <= {"failure", "planned", "ambiguous"}
