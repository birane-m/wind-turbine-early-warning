"""Applique la méthode de Kelmarsh à un autre parc, sans rien régler de nouveau.

La température normale est réapprise sur le nouveau parc (2016 à 2018), car les
machines sont différentes. Tout le reste est repris de Kelmarsh : variables,
modèle, règle d'alerte et règles de comptage.

Deux seuils sont comparés :
    transferred   celui de Kelmarsh, lu dans results/alert_summary.csv
    recalibrated  celui que donne la même règle de budget sur 2019 à 2021

Comme à Kelmarsh, le résultat principal garde les jours qui suivent une longue
visite (skip_visits = False) et la variante les ignore (skip_visits = True).

Exemple :
    python3 evaluate_new_farm.py    # après build_dataset.py --farm penmanshiel

Fichiers produits, dans results/penmanshiel :
    model_errors.csv, alert_summary.csv, alert_cases.csv, alert_false_alarms.csv
"""

import argparse
from itertools import product

import pandas as pd

from early_warning.alerts import lowest_threshold, scores_by_turbine
from early_warning.evaluation import chance_level, evaluate, observed_years
from early_warning.farms import FARMS
from early_warning.features import TARGET, add_features, to_hourly
from early_warning.models import errors, fit_best
from early_warning.periods import load_replacements
from evaluate_alerts import ALERTS_PER_YEAR, TEST, TUNING, WINDOW_DAYS
from train_models import PERIODS, TRAIN_END

MODELS = ["mean", "ridge"]  # le repère sans modèle et le modèle retenu à Kelmarsh


def predict(hourly, features):
    """Température attendue par chaque modèle, et erreurs sur les heures saines."""
    complete = hourly.dropna(subset=[*features, TARGET])
    healthy = complete[complete["healthy"]]
    train = healthy[healthy["time"] < TRAIN_END]
    print(f"Apprentissage : {len(train)} heures saines, avant le {TRAIN_END}")

    predictions = complete[["time", "turbine", "running", "after_visit", "healthy", TARGET]].copy()
    rows = []
    for name in MODELS:
        model, best = fit_best(name, train, features, TARGET)
        predictions[name] = model.predict(complete[features])
        row = {"model": name, "settings": best["settings"], "cv_mae": best["mae"]}
        for period, (start, end) in PERIODS.items():
            part = predictions[predictions["healthy"] & predictions["time"].between(start, end)]
            row[f"{period}_mae"] = errors(part[TARGET], part[name])["mae"]
        rows.append(row)
    return predictions, pd.DataFrame(rows)


def evaluate_thresholds(predictions, replacements, reference):
    """Compare le seuil repris de Kelmarsh et le seuil recalculé sur le nouveau parc."""
    summary, all_cases, all_false = [], [], []
    for name, skip_visits in product(MODELS, (False, True)):
        scores = scores_by_turbine(predictions, predictions[TARGET] - predictions[name],
                                   WINDOW_DAYS, baseline=True, skip_visits=skip_visits)
        years = observed_years(scores, replacements, *TEST)
        kelmarsh = reference[(reference["model"] == name)
                             & (reference["skip_visits"] == skip_visits)]
        thresholds = {
            "transferred": kelmarsh["threshold"].iloc[0],
            "recalibrated": lowest_threshold(scores, *TUNING, ALERTS_PER_YEAR),
        }
        for origin, threshold in thresholds.items():
            label = {"model": name, "skip_visits": skip_visits, "origin": origin}
            cases, false_alarms, _ = evaluate(scores, threshold, replacements, *TEST)
            summary.append({
                **label, "threshold": threshold,
                "detected": int(cases["lead_days"].notna().sum()), "cases": len(cases),
                "false_alarms": len(false_alarms), "observed_years": years,
                "false_alarms_per_turbine_year": len(false_alarms) / years,
                "chance_level": chance_level(scores, threshold, replacements, *TEST,
                                             observed_only=True),
            })
            all_cases.append(cases.assign(**label))
            all_false.append(false_alarms.assign(**label))
    return pd.DataFrame(summary), pd.concat(all_cases), pd.concat(all_false)


def main():
    parser = argparse.ArgumentParser(description="Évalue la méthode sur un autre parc.")
    parser.add_argument("--farm", choices=[f for f in FARMS if f != "kelmarsh"],
                        default="penmanshiel")
    farm = FARMS[parser.parse_args().farm]
    farm.results.mkdir(parents=True, exist_ok=True)

    hourly, features = add_features(to_hourly(pd.read_parquet(farm.processed / "measures.parquet")))
    predictions, model_errors = predict(hourly, features)
    predictions.to_parquet(farm.processed / "predictions.parquet", index=False)

    reference = pd.read_csv(FARMS["kelmarsh"].results / "alert_summary.csv")
    summary, cases, false_alarms = evaluate_thresholds(
        predictions, load_replacements(farm.replacements), reference)
    cases["lead_days"] = cases["lead_days"].round(1)

    model_errors.round(3).to_csv(farm.results / "model_errors.csv", index=False)
    summary.round(2).to_csv(farm.results / "alert_summary.csv", index=False)
    cases.to_csv(farm.results / "alert_cases.csv", index=False)
    false_alarms.to_csv(farm.results / "alert_false_alarms.csv", index=False)

    print("\nErreurs sur les périodes saines (°C) :")
    print(model_errors.round(2).to_string(index=False))
    print(f"\nAlertes à {farm.name}, 2022 à 2024 :")
    print(summary.round(2).to_string(index=False))
    print("\nJours d'anticipation (vide : non détecté) :")
    print(cases.pivot(index=["model", "skip_visits", "origin"], columns="turbine",
                      values="lead_days").add_prefix("T").to_string())


if __name__ == "__main__":
    main()
