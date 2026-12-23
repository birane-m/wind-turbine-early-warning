"""Apprend et compare les modèles de température normale du roulement.

Apprentissage et réglages : 2016 à 2018. Contrôle : années suivantes.

Exemple :
    python3 train_models.py    # lit data/processed, écrit dans results et data/processed

Fichiers produits :
    results/model_errors.csv          erreur de chaque modèle sur les périodes saines
    data/processed/predictions.parquet température attendue, par modèle et par heure
"""

import argparse
import time
from pathlib import Path

import pandas as pd

from early_warning.features import TARGET, add_features, to_hourly
from early_warning.models import MODELS, errors, fit_best

TRAIN_END = "2019-01-01"
PERIODS = {
    "tuning": ("2019-01-01", "2022-01-01"),  # servira à régler l'alerte
    "test": ("2022-01-01", "2025-01-01"),
}


def compare(hourly, features):
    """Apprend chaque modèle ; renvoie les erreurs et les températures attendues."""
    complete = hourly.dropna(subset=[*features, TARGET])
    healthy = complete[complete["healthy"]]
    train = healthy[healthy["time"] < TRAIN_END]
    print(f"Apprentissage : {len(train)} heures saines, avant le {TRAIN_END}")

    predictions = complete[["time", "turbine", "running", "after_visit", "healthy", TARGET]].copy()
    rows = []
    for name in MODELS:
        begin = time.time()
        model, best = fit_best(name, train, features, TARGET)
        predictions[name] = model.predict(complete[features])
        row = {"model": name, "settings": best["settings"],
               "cv_mae": best["mae"], "cv_rmse": best["rmse"]}
        for period, (start, end) in PERIODS.items():
            part = predictions[predictions["healthy"] & (predictions["time"] >= start)
                               & (predictions["time"] < end)]
            score = errors(part[TARGET], part[name])
            row[f"{period}_mae"], row[f"{period}_rmse"] = score["mae"], score["rmse"]
        rows.append(row)
        print(f"  {name} : {time.time() - begin:.0f} s")
    return pd.DataFrame(rows), predictions


def main():
    parser = argparse.ArgumentParser(description="Compare les modèles de température normale.")
    parser.add_argument("--data", type=Path, default=Path("data/processed"))
    parser.add_argument("--results", type=Path, default=Path("results"))
    args = parser.parse_args()

    measures = pd.read_parquet(args.data / "measures.parquet")
    hourly, features = add_features(to_hourly(measures))
    scores, predictions = compare(hourly, features)

    args.results.mkdir(exist_ok=True)
    scores.round(3).to_csv(args.results / "model_errors.csv", index=False)
    predictions.to_parquet(args.data / "predictions.parquet", index=False)
    print("\nErreurs sur les périodes saines (°C) :")
    print(scores.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
