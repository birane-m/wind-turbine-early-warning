"""Transformation des écarts de température en alertes."""

import numpy as np
import pandas as pd

MIN_SHARE = 0.25   # part minimale d'heures disponibles dans la fenêtre
MERGE_DAYS = 7     # deux dépassements plus rapprochés forment une seule alerte

# Niveau habituel de chaque éolienne : médiane des écarts sur un an, arrêtée
# 60 jours plus tôt pour ne pas absorber une usure en cours.
BASELINE_DAYS = 365
BASELINE_LAG_DAYS = 60
BASELINE_MIN_HOURS = 500


def usable_hours(table, skip_visits):
    """Heures où l'erreur d'un modèle est exploitable."""
    usable = table["running"]
    if skip_visits:
        usable = usable & ~table["after_visit"]
    return usable


def anomaly_score(times, gap, window_days, baseline):
    """Écart médian des derniers jours, pour une éolienne.

    Avec `baseline`, on retire le niveau habituel de l'éolienne : le score mesure
    alors une hausse récente, et non un décalage installé depuis longtemps.
    """
    series = pd.Series(np.asarray(gap, dtype=float), index=pd.DatetimeIndex(times)).dropna()
    needed = int(24 * window_days * MIN_SHARE)
    score = series.rolling(f"{window_days}D", min_periods=needed).median()
    if baseline:
        usual = series.rolling(f"{BASELINE_DAYS}D", min_periods=BASELINE_MIN_HOURS).median()
        usual.index = usual.index + pd.Timedelta(days=BASELINE_LAG_DAYS)
        score = score - usual.reindex(score.index, method="ffill")
    return score.dropna()


def find_alerts(score, threshold):
    """Périodes où le score dépasse le seuil : une ligne par alerte.

    Une alerte se ferme si le score est redescendu et n'a plus dépassé le seuil
    pendant MERGE_DAYS jours. Une absence de données ne la ferme pas.
    """
    is_above = score > threshold
    above = score.index[is_above]
    if len(above) == 0:
        return pd.DataFrame(columns=["start", "end"])
    long_pause = above.to_series().diff() > pd.Timedelta(days=MERGE_DAYS)
    # Nombre de scores sous le seuil observés jusqu'ici : s'il a augmenté depuis
    # le dépassement précédent, le score est bien redescendu entre-temps.
    went_down = (~is_above).cumsum()[is_above].diff() > 0
    group = (long_pause & went_down).cumsum()
    return above.to_series().groupby(group.to_numpy()).agg(start="min", end="max")


def scores_by_turbine(table, error, window_days, baseline, skip_visits):
    """Score de chaque éolienne. `error` : erreur du modèle, une valeur par ligne de `table`."""
    error = error.where(usable_hours(table, skip_visits))
    return {
        turbine: anomaly_score(times, error.loc[times.index], window_days, baseline)
        for turbine, times in table.groupby("turbine")["time"]
    }


def count_alerts(scores, threshold, start, end):
    """Nombre total d'alertes entre deux dates."""
    total = 0
    for score in scores.values():
        inside = score[(score.index >= start) & (score.index < end)]
        total += len(find_alerts(inside, threshold))
    return total


def lowest_threshold(scores, start, end, alerts_per_year, candidates=np.arange(1, 15.1, 0.25)):
    """Plus petit seuil qui respecte le budget d'alertes par éolienne et par an.

    On exige que tous les seuils supérieurs le respectent aussi : le nombre
    d'alertes ne baisse pas toujours régulièrement quand le seuil monte.
    """
    years = (pd.Timestamp(end) - pd.Timestamp(start)).days / 365.25
    budget = alerts_per_year * years * len(scores)
    chosen = None
    for threshold in sorted(candidates, reverse=True):
        if count_alerts(scores, threshold, start, end) > budget:
            break
        chosen = float(threshold)
    return chosen


def threshold_grid(scores, start, end, size=400):
    """Seuils à essayer quand l'erreur n'est pas en °C : de zéro au maximum observé."""
    highest = max(s[(s.index >= start) & (s.index < end)].max() for s in scores.values())
    return np.linspace(0, highest, size + 1)[1:]
