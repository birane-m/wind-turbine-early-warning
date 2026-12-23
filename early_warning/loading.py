"""Lecture des archives publiées par Cubico : mesures toutes les 10 minutes et événements."""

import io
import re
import zipfile
from pathlib import Path

import pandas as pd

# Signaux gardés : nom dans les fichiers (sans l'unité) -> nom de colonne.
# Ce sont des moyennes sur 10 minutes.
SIGNALS = {
    # Conditions de fonctionnement
    "Wind speed": "wind_speed",
    "Power": "power",
    "Rotor speed": "rotor_speed",
    "Generator RPM": "generator_speed",
    # Température extérieure et de la nacelle
    "Nacelle ambient temperature": "temp_ambient",
    "Nacelle temperature": "temp_nacelle",
    # Génératrice (le roulement arrière est le composant surveillé)
    "Generator bearing rear temperature": "temp_generator_bearing_rear",
    "Generator bearing front temperature": "temp_generator_bearing_front",
    "Stator temperature 1": "temp_stator",
    # Reste de la chaîne mécanique
    "Front bearing temperature": "temp_front_bearing",
    "Rear bearing temperature": "temp_rear_bearing",
    "Rotor bearing temp": "temp_rotor_bearing",
    "Gear oil temperature": "temp_gear_oil",
    "Gear oil inlet temperature": "temp_gear_oil_inlet",
    # Autres équipements
    "Transformer temperature": "temp_transformer",
    "Transformer cell temperature": "temp_transformer_cell",
    "Ambient temperature (converter)": "temp_converter_ambient",
    "Hub temperature": "temp_hub",
    "Temp. top box": "temp_top_box",
}

# Plages physiquement possibles. Une sonde débranchée affiche par exemple 324 °C,
# ce qui arrive pendant le remplacement d'un composant.
TEMPERATURE_RANGE = (-40, 150)
VALID_RANGES = {
    "wind_speed": (0, 60),
    "power": (-100, 2300),  # puissance nominale : 2050 kW
    "rotor_speed": (0, 20),  # régime nominal : environ 15 tr/min
    # Régime nominal : environ 1800 tr/min. À l'arrêt, la mesure oscille autour de
    # zéro : un petit négatif est normal, un grand signale un capteur en défaut.
    "generator_speed": (-20, 2400),
}

EVENT_COLUMNS = {
    "Timestamp start": "start",
    "Timestamp end": "end",
    "Status": "status",
    "Code": "code",
    "Message": "message",
    "Comment": "comment",
    "Service contract category": "contract_category",
    "IEC category": "iec_category",
}

STEP = "10min"
TIME_TYPE = "datetime64[us]"  # précision fixée, sinon pandas la déduit des données


def read_table(archive, member, first_column, usecols=None):
    """Lit un CSV précédé de lignes de commentaires.

    La ligne d'en-tête est la première qui commence par `first_column`,
    avec ou sans « # » devant.
    """
    with archive.open(member) as raw:
        text = io.TextIOWrapper(raw, encoding="utf-8-sig", errors="replace")
        for line in text:
            header = line.lstrip("# ").strip()
            if header.startswith(first_column):
                break
        else:
            raise ValueError(f"{member} : colonne « {first_column} » introuvable")
        columns = pd.read_csv(io.StringIO(header), nrows=0).columns
        return pd.read_csv(text, names=columns, usecols=usecols, low_memory=False)


def list_members(archive, prefix):
    """Fichiers CSV de l'archive dont le nom commence par `prefix`."""
    return sorted(
        m for m in archive.namelist()
        if Path(m).name.startswith(prefix) and m.endswith(".csv")
    )


def turbine_number(member):
    return int(re.search(r"_(?:Kelmarsh|Penmanshiel)_(\d+)_", Path(member).name).group(1))


def signal_name(column):
    """« Power (kW) » devient « Power »."""
    return re.sub(r"\s*\([^()]*\)$", "", column).strip()


def read_measures(archive, member):
    """Lit un fichier de mesures : une ligne par horodatage, une colonne par signal."""
    table = read_table(
        archive, member, "Date and time",
        usecols=lambda c: c == "Date and time" or signal_name(c) in SIGNALS,
    )
    table = table.rename(columns=lambda c: SIGNALS.get(signal_name(c), c))
    missing = set(SIGNALS.values()) - set(table.columns)
    if missing:
        raise ValueError(f"{member} : signaux absents {sorted(missing)}")

    time = pd.to_datetime(table.pop("Date and time")).astype(TIME_TYPE)
    table = table[list(SIGNALS.values())].apply(pd.to_numeric, errors="coerce")
    table.index = pd.DatetimeIndex(time, name="time")

    # Depuis 2023, chaque horodatage est répété une quarantaine de fois avec des
    # lignes presque toutes vides. On garde la première valeur de chaque signal.
    table = table.dropna(how="all")
    if table.index.has_duplicates:
        table = table.groupby(level="time").first()
    return table.sort_index()


def remove_impossible_values(table):
    """Remplace par du vide les valeurs hors des plages physiques.

    Renvoie la table nettoyée et le nombre de valeurs retirées par signal.
    """
    cleaned = table.copy()
    removed = {}
    for column in table.columns:
        low, high = VALID_RANGES.get(column, TEMPERATURE_RANGE)
        valid = table[column].between(low, high) | table[column].isna()
        cleaned[column] = table[column].where(valid)
        removed[column] = int((~valid).sum())
    return cleaned, pd.Series(removed)


def load_measures(archives):
    """Réunit les mesures de toutes les années, sur une grille régulière de 10 minutes.

    Un trou dans les données devient une ligne vide : les moyennes glissantes
    calculées plus tard portent ainsi toujours sur la bonne durée.
    """
    parts = {}
    for path in archives:
        with zipfile.ZipFile(path) as archive:
            for member in list_members(archive, "Turbine_Data_"):
                table = read_measures(archive, member)
                parts.setdefault(turbine_number(member), []).append(table)
        print(f"  {Path(path).name} lu")
    if not parts:
        raise ValueError("Aucun fichier de mesures dans les archives")

    tables, removed = [], 0
    for turbine, tables_of_turbine in sorted(parts.items()):
        table = pd.concat(tables_of_turbine)
        table = table[~table.index.duplicated()].sort_index()
        table, removed_here = remove_impossible_values(table)
        removed = removed + removed_here
        table = table.asfreq(STEP).astype("float32")
        table.insert(0, "turbine", turbine)
        tables.append(table.reset_index())
    return pd.concat(tables, ignore_index=True), removed


def load_events(archives):
    """Réunit les journaux d'événements de toutes les années."""
    tables = []
    for path in archives:
        with zipfile.ZipFile(path) as archive:
            for member in list_members(archive, "Status_"):
                table = read_table(archive, member, "Timestamp start")
                table = table[list(EVENT_COLUMNS)].rename(columns=EVENT_COLUMNS)
                table.insert(0, "turbine", turbine_number(member))
                tables.append(table)
    if not tables:
        raise ValueError("Aucun journal d'événements dans les archives")

    events = pd.concat(tables, ignore_index=True)
    events["start"] = pd.to_datetime(events["start"], errors="coerce").astype(TIME_TYPE)
    # Un événement ponctuel n'a pas de fin : la durée reste alors vide.
    events["end"] = pd.to_datetime(events["end"], errors="coerce").astype(TIME_TYPE)
    events["hours"] = (events["end"] - events["start"]).dt.total_seconds() / 3600
    for column in ("status", "message", "comment", "contract_category", "iec_category"):
        events[column] = events[column].astype("string")

    # Un événement à cheval sur deux années peut figurer dans les deux fichiers.
    events = events.drop_duplicates(["turbine", "start", "end", "code", "status"])
    return events.sort_values(["turbine", "start"]).reset_index(drop=True)
