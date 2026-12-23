"""Apprend l'ACP et l'autoencodeur sur 2016 à 2018 et calcule leurs erreurs.

Exemple :
    python3 train_reconstruction.py    # après build_dataset.py

Fichier produit :
    data/processed/reconstruction_errors.parquet
"""

import argparse
from pathlib import Path

import pandas as pd

from early_warning.features import TARGET, to_hourly
from early_warning.loading import SIGNALS
from early_warning.reconstruction import reconstruction_errors

TRAIN_END = "2019-01-01"


def main():
    parser = argparse.ArgumentParser(description="Apprend l'ACP et l'autoencodeur.")
    parser.add_argument("--data", type=Path, default=Path("data/processed"))
    args = parser.parse_args()

    hourly = to_hourly(pd.read_parquet(args.data / "measures.parquet"))
    signals = list(SIGNALS.values())
    errors, n_components = reconstruction_errors(hourly, signals, TARGET, TRAIN_END)
    errors.to_parquet(args.data / "reconstruction_errors.parquet", index=False)

    kept = len(errors) / hourly[TARGET].notna().sum()
    print(f"{len(signals)} signaux, {n_components} composantes, {kept:.1%} des heures gardées")
    healthy = errors[errors["healthy"]]
    print("\nErreur moyenne sur les heures saines, par année :")
    columns = [c for c in errors if c.startswith(("pca", "autoencoder"))]
    print(healthy.groupby(healthy["time"].dt.year)[columns].mean().round(2).to_string())


if __name__ == "__main__":
    main()
