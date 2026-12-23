"""Confrontation des alertes aux remplacements de roulement connus.

Règles de comptage, pour un remplacement :
- il est détecté si une alerte est active dans les 14 jours qui précèdent l'arrêt ;
- l'anticipation va du début de cette alerte à l'arrêt, plafonnée à 90 jours ;
- toute alerte qui touche la période allant de 90 jours avant l'arrêt à 14 jours
  après la remise en service lui est rattachée ;
- toutes les autres alertes sont fausses.
"""

import pandas as pd

from early_warning.alerts import find_alerts
from early_warning.periods import DAYS_BEFORE_REPLACEMENT

ACTIVE_DAYS = 14
RECOVERY_DAYS = 14


def lead_days(alerts, stop):
    """Jours d'anticipation avant l'arrêt, ou None si aucune alerte n'est active."""
    before = alerts[alerts["start"] < stop]
    active = before[before["end"] >= stop - pd.Timedelta(days=ACTIVE_DAYS)]
    if active.empty:
        return None
    days = (stop - active["start"].min()).total_seconds() / 86400
    return min(days, DAYS_BEFORE_REPLACEMENT)


def linked_period(case):
    return (case.stop - pd.Timedelta(days=DAYS_BEFORE_REPLACEMENT),
            case.back_in_service + pd.Timedelta(days=RECOVERY_DAYS))


def evaluate(scores, threshold, replacements, start, end):
    """Renvoie l'anticipation par cas et la liste des fausses alarmes de la période."""
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    cases, false_alarms, watched_days = [], [], 0.0
    for turbine, score in scores.items():
        alerts = find_alerts(score[score.index < end], threshold)
        alerts = alerts[alerts["end"] >= start - pd.Timedelta(days=DAYS_BEFORE_REPLACEMENT)]
        own = replacements[replacements["turbine"] == turbine]

        linked = pd.Series(False, index=alerts.index)
        watched_days += (end - start).days
        for case in own.itertuples():
            cases.append({"turbine": turbine, "kind": case.kind, "stop": case.stop,
                          "lead_days": lead_days(alerts, case.stop)})
            first, last = linked_period(case)
            linked |= (alerts["start"] <= last) & (alerts["end"] >= first)
            watched_days -= (min(last, end) - max(first, start)).total_seconds() / 86400
        false = alerts[~linked & (alerts["start"] >= start)]
        false_alarms.append(false.assign(turbine=turbine))

    cases = pd.DataFrame(cases).sort_values("stop").reset_index(drop=True)
    cases["lead_days"] = cases["lead_days"].astype(float)
    false_alarms = pd.concat(false_alarms, ignore_index=True)
    return cases, false_alarms, watched_days / 365.25


def observed_years(scores, replacements, start, end):
    """Années de surveillance réelles, hors périodes rattachées à un remplacement.

    On ne compte que les jours où un score existe : utile quand il manque des mois
    entiers de données pour certaines éoliennes.
    """
    days = 0
    for turbine, score in scores.items():
        dates = pd.DatetimeIndex(score.index[(score.index >= start) & (score.index < end)])
        for case in replacements[replacements["turbine"] == turbine].itertuples():
            first, last = linked_period(case)
            dates = dates[(dates < first) | (dates > last)]
        days += dates.normalize().nunique()
    return days / 365.25


def chance_level(scores, threshold, replacements, start, end, step_days=7, observed_only=False):
    """Part de dates quelconques, loin de tout remplacement, qui seraient « détectées ».

    Elle dit ce que vaudrait la détection si les alertes tombaient au hasard.
    Avec `observed_only`, les dates sans aucun score récent sont écartées.
    """
    found = total = 0
    for turbine, score in scores.items():
        alerts = find_alerts(score, threshold)
        own = replacements[replacements["turbine"] == turbine]
        for date in pd.date_range(start, end, freq=f"{step_days}D"):
            periods = [linked_period(case) for case in own.itertuples()]
            if any(first <= date <= last for first, last in periods):
                continue
            recent = score[(score.index < date) & (score.index >= date - pd.Timedelta(days=ACTIVE_DAYS))]
            if observed_only and recent.empty:
                continue
            total += 1
            found += lead_days(alerts, date) is not None
    return found / total
