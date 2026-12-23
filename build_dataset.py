"""Construit les tables de travail en Parquet à partir des archives d'un parc.

Exemples :
    python3 build_dataset.py                     # Kelmarsh
    python3 build_dataset.py --farm penmanshiel
    python3 build_dataset.py --events-only       # journaux seuls, plus rapide

Fichiers produits, dans le dossier processed du parc :
    measures.parquet   mesures toutes les 10 minutes, par éolienne, avec les périodes
    events.parquet     journaux d'événements
    comments.csv       événements commentés, d'où viennent les remplacements connus
"""

import argparse

from early_warning.farms import FARMS, add_farm_argument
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
    add_farm_argument(parser)
    parser.add_argument("--events-only", action="store_true",
                        help="ne lit que les journaux d'événements")
    args = parser.parse_args()

    farm = FARMS[args.farm]
    archives = farm.archives()
    out = farm.processed
    out.mkdir(parents=True, exist_ok=True)

    print("Lecture des événements...")
    events = load_events(archives)
    events.to_parquet(out / "events.parquet", index=False)
    comments = events[events["comment"].notna()]
    comments.to_csv(out / "comments.csv", index=False)
    print(f"  {len(events)} événements, {len(comments)} commentés")
    if args.events_only:
        return

    print("Lecture des mesures...")
    measures, removed = load_measures(archives)
    measures = label_periods(measures, events, load_replacements(farm.replacements))
    measures.to_parquet(out / "measures.parquet", index=False)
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
