"""Construit les tables de travail en Parquet à partir des archives de Kelmarsh.

Exemple :
    python3 build_dataset.py    # lit data/raw, écrit dans data/processed

Fichiers produits :
    measures.parquet   mesures toutes les 10 minutes, par éolienne, avec les périodes
    events.parquet     journaux d'événements
"""

import argparse
from pathlib import Path

from early_warning.loading import load_events, load_measures
from early_warning.periods import label_periods, load_replacements

TARGET = "temp_generator_bearing_rear"


def show_share(title, mask, turbine, year):
    """Affiche une part en %, par éolienne et par année."""
    share = 100 * mask.groupby([turbine[mask.index], year[mask.index]]).mean()
    print(f"\n{title} (%) :")
    print(share.round(1).unstack().to_string())


def main():
    parser = argparse.ArgumentParser(description="Construit les tables en Parquet.")
    parser.add_argument("--raw", type=Path, default=Path("data/raw"))
    parser.add_argument("--out", type=Path, default=Path("data/processed"))
    args = parser.parse_args()

    archives = sorted(args.raw.glob("Kelmarsh_SCADA_*.zip"))
    if not archives:
        raise SystemExit(f"Aucune archive dans {args.raw} : lancer d'abord download_data.py")
    args.out.mkdir(parents=True, exist_ok=True)

    print("Lecture des événements...")
    events = load_events(archives)
    events.to_parquet(args.out / "events.parquet", index=False)
    print(f"  {len(events)} événements, {events['comment'].notna().sum()} commentés")

    print("Lecture des mesures...")
    measures, removed = load_measures(archives)
    measures = label_periods(measures, events, load_replacements())
    measures.to_parquet(args.out / "measures.parquet", index=False)
    print(f"  {len(measures)} lignes, du {measures['time'].min()} au {measures['time'].max()}")

    print("\nValeurs impossibles retirées, par signal :")
    print(removed[removed > 0].to_string() if removed.any() else "  aucune")

    year = measures["time"].dt.year.rename("year")
    present = measures[TARGET].notna()
    show_share("Mesures présentes pour le roulement arrière", present, measures["turbine"], year)
    show_share("Mesures saines, parmi les mesures présentes",
               measures["healthy"][present], measures["turbine"], year)


if __name__ == "__main__":
    main()
