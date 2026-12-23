"""Passage à l'heure et variables d'entrée des modèles."""

import pandas as pd

TARGET = "temp_generator_bearing_rear"
FLAGS = ["running", "after_visit", "healthy"]

# Conditions subies par la machine : elles expliquent la température du roulement
# sans dépendre de son état. On n'utilise donc aucune autre température interne.
INSTANT = ["wind_speed", "power", "rotor_speed", "temp_ambient"]

# Le roulement chauffe et refroidit lentement : on ajoute les moyennes des heures passées.
SLOW = ["power", "rotor_speed", "temp_ambient"]
WINDOWS = (3, 6, 12, 24)  # heures


def to_hourly(measures):
    """Moyennes horaires par éolienne, sur une grille régulière.

    Une heure n'est saine (ou en marche) que si toutes ses mesures le sont.
    Une seule mesure après une visite suffit à marquer l'heure entière.
    """
    signals = [c for c in measures.columns if c not in ("time", "turbine", *FLAGS)]
    tables = []
    for turbine, group in measures.groupby("turbine"):
        hours = group.set_index("time").resample("1h")
        table = hours[signals].mean()
        table["running"] = hours["running"].min().fillna(False).astype(bool)
        table["healthy"] = hours["healthy"].min().fillna(False).astype(bool)
        table["after_visit"] = hours["after_visit"].max().fillna(False).astype(bool)
        table.insert(0, "turbine", turbine)
        tables.append(table.reset_index())
    return pd.concat(tables, ignore_index=True)


def add_features(hourly):
    """Ajoute les moyennes glissantes et l'identité de l'éolienne.

    Chaque moyenne porte sur l'heure courante et les précédentes, jamais sur l'avenir.
    Renvoie la table complétée et la liste des variables d'entrée.
    """
    hourly = hourly.sort_values(["turbine", "time"]).reset_index(drop=True)
    names = list(INSTANT)
    for column in SLOW:
        by_turbine = hourly.groupby("turbine")[column]
        for window in WINDOWS:
            name = f"{column}_{window}h"
            means = by_turbine.rolling(window, min_periods=window).mean()
            hourly[name] = means.reset_index(level=0, drop=True)
            names.append(name)
    for turbine in sorted(hourly["turbine"].unique()):
        name = f"turbine_{turbine}"
        hourly[name] = (hourly["turbine"] == turbine).astype(float)
        names.append(name)
    return hourly, names
