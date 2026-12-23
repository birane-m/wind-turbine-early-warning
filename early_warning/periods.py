"""Périodes de fonctionnement normal, interventions et remplacements de roulement."""

from pathlib import Path

import numpy as np
import pandas as pd

REPLACEMENTS_FILE = Path(__file__).parent.parent / "reference" / "bearing_replacements.csv"

# Production
MIN_POWER = 50          # kW : en dessous, le composant ne chauffe presque pas
MIN_STOP_HOURS = 0.05   # les tests de batterie, plus courts, sont ignorés
HOURS_AFTER_STOP = 3    # temps laissé au composant pour revenir en température

# Interventions sur place : la température reste perturbée quelques jours.
VISIT_CODES = (20, 25)       # « Manual stop - on site », « Manual stop without login »
VISIT_GAP_DAYS = 3           # des interventions plus rapprochées forment une seule visite
MIN_VISIT_HOURS = 4          # les visites courtes n'ont presque pas d'effet
DAYS_AFTER_VISIT = 5

# Avant un remplacement, le roulement est peut-être déjà usé.
DAYS_BEFORE_REPLACEMENT = 90


def load_replacements(path=REPLACEMENTS_FILE):
    """Remplacements connus du roulement arrière de la génératrice."""
    return pd.read_csv(path, parse_dates=["stop", "back_in_service"])


def find_visits(events):
    """Réunit les interventions sur place en visites, avec le temps passé sur place."""
    stops = events[(events["status"] == "Stop") & events["code"].isin(VISIT_CODES)].copy()
    # Fin absente ou antérieure au début : l'intervention est comptée comme ponctuelle.
    stops["end"] = stops["end"].where(stops["end"] >= stops["start"], stops["start"])
    stops["hours"] = (stops["end"] - stops["start"]).dt.total_seconds() / 3600

    visits = []
    for turbine, group in stops.sort_values("start").groupby("turbine"):
        gap = group["start"] - group["end"].cummax().shift()
        visit = (gap > pd.Timedelta(days=VISIT_GAP_DAYS)).cumsum()
        merged = group.groupby(visit).agg(
            start=("start", "min"), end=("end", "max"), hours=("hours", "sum")
        )
        merged.insert(0, "turbine", turbine)
        visits.append(merged)
    if not visits:
        return pd.DataFrame(columns=["turbine", "start", "end", "hours"])
    return pd.concat(visits, ignore_index=True)


def inside(times, starts, ends):
    """Indique, pour chaque date triée, si elle tombe dans un des intervalles [début, fin]."""
    times = pd.DatetimeIndex(times)
    first = times.searchsorted(pd.DatetimeIndex(starts), side="left")
    last = times.searchsorted(pd.DatetimeIndex(ends), side="right")
    # +1 à chaque entrée dans un intervalle, -1 à chaque sortie.
    change = np.zeros(len(times) + 1, dtype=int)
    np.add.at(change, first, 1)
    np.add.at(change, last, -1)
    return change[:-1].cumsum() > 0


def label_periods(measures, events, replacements):
    """Ajoute trois colonnes booléennes aux mesures.

    running      l'éolienne produit et aucun arrêt n'est récent
    after_visit  une visite longue est en cours ou récente
    healthy      utilisable pour apprendre le comportement normal
    """
    stops = events[(events["status"] == "Stop") & (events["hours"] > MIN_STOP_HOURS)]
    visits = find_visits(events)
    visits = visits[visits["hours"] >= MIN_VISIT_HOURS]

    labelled = []
    for turbine, group in measures.groupby("turbine"):
        group = group.sort_values("time").copy()
        times = group["time"]
        own_stops = stops[stops["turbine"] == turbine]
        own_visits = visits[visits["turbine"] == turbine]
        own_replacements = replacements[replacements["turbine"] == turbine]

        stopped = inside(times, own_stops["start"],
                         own_stops["end"] + pd.Timedelta(hours=HOURS_AFTER_STOP))
        worn = inside(times,
                      own_replacements["stop"] - pd.Timedelta(days=DAYS_BEFORE_REPLACEMENT),
                      own_replacements["back_in_service"])

        group["running"] = (group["power"] > MIN_POWER).to_numpy() & ~stopped
        group["after_visit"] = inside(times, own_visits["start"],
                                      own_visits["end"] + pd.Timedelta(days=DAYS_AFTER_VISIT))
        group["healthy"] = group["running"] & ~group["after_visit"] & ~worn
        labelled.append(group)
    return pd.concat(labelled, ignore_index=True)
