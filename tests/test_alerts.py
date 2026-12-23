"""Tests du score, des alertes et de leur évaluation."""

import numpy as np
import pandas as pd
import pytest

from early_warning.alerts import anomaly_score, count_alerts, find_alerts, lowest_threshold, scores_by_turbine, threshold_grid
from early_warning.evaluation import chance_level, evaluate, observed_years


def hourly_series(start, end, value=0.0):
    times = pd.date_range(start, end, freq="1h")
    return pd.Series(value, index=times)


def one_case(stop, back, turbine=1):
    return pd.DataFrame({"turbine": [turbine], "stop": [pd.Timestamp(stop)],
                         "back_in_service": [pd.Timestamp(back)], "kind": ["failure"]})


def test_short_spike_does_not_move_the_score():
    gap = hourly_series("2020-01-01", "2020-03-01")
    gap["2020-02-01":"2020-02-03"] = 30.0
    score = anomaly_score(gap.index, gap, window_days=14, baseline=False)
    assert score.max() == 0


def test_score_only_uses_the_past():
    gap = hourly_series("2018-01-01", "2020-12-31")
    changed = gap.copy()
    changed["2020-06-01":] = 50.0
    for baseline in (False, True):
        before = anomaly_score(gap.index, gap, 14, baseline)[:"2020-05-31"]
        after = anomaly_score(gap.index, changed, 14, baseline)[:"2020-05-31"]
        pd.testing.assert_series_equal(before, after)


def test_baseline_forgives_an_old_offset():
    gap = hourly_series("2018-01-01", "2020-12-31")
    gap["2019-01-01":] = 5.0
    score = anomaly_score(gap.index, gap, 14, baseline=True)
    assert score["2019-01-20"].max() == 5
    assert score["2020-12-01"].max() == 0


def test_close_exceedances_form_one_alert():
    score = hourly_series("2020-01-01", "2020-02-29")
    score["2020-01-05":"2020-01-06"] = 3.0
    score["2020-01-10":"2020-01-11"] = 3.0
    score["2020-02-10":"2020-02-11"] = 3.0
    alerts = find_alerts(score, 2)
    assert alerts["start"].dt.strftime("%m-%d").tolist() == ["01-05", "02-10"]
    assert find_alerts(score, 5).empty


def test_missing_data_does_not_close_an_alert():
    score = hourly_series("2020-01-01", "2020-02-29")
    score["2020-01-10":"2020-01-31"] = 3.0
    score = score.drop(score["2020-01-15":"2020-01-25"].index)
    alerts = find_alerts(score, 2)
    assert len(alerts) == 1
    assert (alerts["start"].iloc[0], alerts["end"].iloc[0].day) == (pd.Timestamp("2020-01-10"), 31)


def test_threshold_respects_the_budget():
    score = hourly_series("2020-01-01", "2020-12-31")
    for month, height in ((2, 2.1), (5, 4.1), (8, 6.1)):
        score[f"2020-{month:02d}-01":f"2020-{month:02d}-03"] = height
    threshold = lowest_threshold({1: score}, "2020-01-01", "2020-12-31", alerts_per_year=1.1)
    assert threshold == pytest.approx(4.25)
    assert count_alerts({1: score}, threshold, "2020-01-01", "2020-12-31") == 1


def test_scores_ignore_stops_and_masked_visits():
    times = pd.date_range("2020-01-01", periods=24 * 40, freq="1h")
    table = pd.DataFrame({"time": times, "turbine": 1, "running": True, "after_visit": False})
    error = pd.Series(1.0, index=table.index)
    table.loc[:99, "running"], error[:100] = False, 99.0
    table.loc[100:399, "after_visit"], error[100:400] = True, 50.0
    scores = scores_by_turbine(table, error, 14, baseline=False, skip_visits=True)
    assert scores[1].unique().tolist() == [1.0]
    assert scores_by_turbine(table, error, 14, False, skip_visits=False)[1].max() == 50


def test_threshold_grid_covers_the_observed_scores():
    grid = threshold_grid({1: hourly_series("2020-01-01", "2020-02-01", 0.4)}, "2020-01-01", "2021-01-01")
    assert grid[0] > 0 and grid[-1] == pytest.approx(0.4)


def test_evaluation_separates_detection_and_false_alarm():
    score = hourly_series("2021-06-01", "2022-12-31")
    score["2022-02-01":"2022-02-03"] = 9.0   # loin de l'arrêt : fausse alarme
    score["2022-09-11":"2022-10-01"] = 9.0   # active à l'arrêt : détection
    healthy = hourly_series("2021-06-01", "2022-12-31")
    cases, false_alarms, years = evaluate(
        {1: score, 2: healthy}, 5, one_case("2022-10-01", "2022-10-05"), "2022-01-01", "2023-01-01")
    assert cases["lead_days"].tolist() == [20]
    assert false_alarms["turbine"].tolist() == [1]
    assert years == pytest.approx((730 - 90 - 4 - 14) / 365.25)


def test_alert_ended_long_before_the_stop_is_not_a_detection():
    score = hourly_series("2021-06-01", "2022-12-31")
    score["2022-08-01":"2022-08-10"] = 9.0
    cases, false_alarms, _ = evaluate(
        {1: score}, 5, one_case("2022-10-01", "2022-10-05"), "2022-01-01", "2023-01-01")
    assert np.isnan(cases["lead_days"].iloc[0])
    assert false_alarms.empty


def test_chance_level_of_silent_and_permanent_alerts():
    case = one_case("2022-10-01", "2022-10-05")
    silent = {1: hourly_series("2021-06-01", "2022-12-31")}
    always = {1: hourly_series("2021-06-01", "2022-12-31", 9.0)}
    assert chance_level(silent, 5, case, "2022-01-01", "2022-12-31") == 0
    assert chance_level(always, 5, case, "2022-01-01", "2022-12-31") == 1


def test_only_observed_days_are_counted():
    score = hourly_series("2022-01-01", "2022-12-31 23:00")
    score = score.drop(score["2022-03-01":"2022-03-31"].index)
    case = one_case("2022-10-01", "2022-10-05")
    years = observed_years({1: score}, case, "2022-01-01", "2023-01-01")
    # 365 jours, moins 31 sans données, moins la période du 3 juillet au 19 octobre.
    assert years == pytest.approx((365 - 31 - 109) / 365.25, abs=2 / 365.25)


def test_chance_level_can_ignore_dates_without_data():
    score = hourly_series("2022-01-01", "2022-06-30", 9.0)
    case = one_case("2025-01-01", "2025-01-02")
    assert chance_level({1: score}, 5, case, "2022-01-08", "2022-12-31") < 0.6
    assert chance_level({1: score}, 5, case, "2022-01-08", "2022-12-31", observed_only=True) == 1
