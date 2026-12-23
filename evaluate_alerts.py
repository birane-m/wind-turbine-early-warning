"""Règle l'alerte sur 2019 à 2021, puis l'évalue sur 2022 à 2024.

Exemple :
    python3 evaluate_alerts.py    # après train_models.py et train_reconstruction.py

Fichiers produits, dans results :
    alert_summary.csv       détections, fausses alarmes et niveau du hasard
    alert_cases.csv         jours d'anticipation pour chaque remplacement
    alert_false_alarms.csv  fausses alarmes, une par ligne
    alert_tradeoff.csv      cas détectés selon le budget de fausses alarmes
"""

import argparse
from pathlib import Path

import pandas as pd

from early_warning.alerts import lowest_threshold, scores_by_turbine, threshold_grid
from early_warning.evaluation import chance_level, evaluate
from early_warning.features import TARGET
from early_warning.periods import load_replacements

TUNING = ("2019-01-01", "2022-01-01")
TEST = ("2022-01-01", "2025-01-01")

# « mean » sert de repère : température habituelle, sans tenir compte des conditions.
SUPERVISED = ["mean", "ridge", "perceptron"]
UNSUPERVISED = ["pca_all", "autoencoder_all", "pca_bearing", "autoencoder_bearing"]
WINDOW_DAYS = 14
ALERTS_PER_YEAR = 1                       # budget par éolienne, sur les années de réglage
BUDGETS = [0.25, 0.5, 1, 1.5, 2, 3, 4]    # pour la courbe de compromis


def main():
    parser = argparse.ArgumentParser(description="Évalue les alertes.")
    parser.add_argument("--data", type=Path, default=Path("data/processed"))
    parser.add_argument("--results", type=Path, default=Path("results"))
    args = parser.parse_args()
    args.results.mkdir(exist_ok=True)

    run(pd.read_parquet(args.data / "predictions.parquet"),
        pd.read_parquet(args.data / "reconstruction_errors.parquet"), args.results)


def run(predictions, reconstruction, results):
    # Pour chaque méthode : la table des heures et l'erreur à surveiller.
    methods = {name: (predictions, predictions[TARGET] - predictions[name]) for name in SUPERVISED}
    methods |= {name: (reconstruction, reconstruction[name]) for name in UNSUPERVISED}

    replacements = load_replacements()
    summary, all_cases, all_false, tradeoff = [], [], [], []

    for model, (table, error) in methods.items():
        for skip_visits in (False, True):
            label = {"model": model, "skip_visits": skip_visits}
            scores = scores_by_turbine(
                table, error, WINDOW_DAYS, baseline=True, skip_visits=skip_visits)
            grid = {} if model in SUPERVISED else {"candidates": threshold_grid(scores, *TUNING)}
            for budget in BUDGETS:
                threshold = lowest_threshold(scores, *TUNING, budget, **grid)
                cases, false_alarms, years = evaluate(scores, threshold, replacements, *TEST)
                row = {
                    **label, "budget": budget, "threshold": threshold,
                    "detected": int(cases["lead_days"].notna().sum()), "cases": len(cases),
                    "median_lead_days": cases["lead_days"].median(),
                    "false_alarms": len(false_alarms),
                    "false_alarms_per_turbine_year": len(false_alarms) / years,
                    "chance_level": chance_level(scores, threshold, replacements, *TEST),
                }
                tradeoff.append(row)
                if budget == ALERTS_PER_YEAR:
                    summary.append(row)
                    all_cases.append(cases.assign(**label))
                    all_false.append(false_alarms.assign(**label))

    summary = pd.DataFrame(summary).round(2)
    cases = pd.concat(all_cases)
    cases["lead_days"] = cases["lead_days"].round(1)
    summary.to_csv(results / "alert_summary.csv", index=False)
    cases.to_csv(results / "alert_cases.csv", index=False)
    pd.concat(all_false).to_csv(results / "alert_false_alarms.csv", index=False)
    pd.DataFrame(tradeoff).round(2).to_csv(results / "alert_tradeoff.csv", index=False)

    for skip_visits, title in ((False, "sans masque des visites"), (True, "avec masque")):
        part = cases[cases["skip_visits"] == skip_visits]
        leads = part.pivot(index="model", columns="turbine", values="lead_days")
        order = part.drop_duplicates("turbine").sort_values("stop")["turbine"]
        leads = leads[order].add_prefix("T")
        shown = summary[summary["skip_visits"] == skip_visits].set_index("model")
        shown = shown[["threshold", "detected", "false_alarms",
                       "false_alarms_per_turbine_year", "chance_level"]].join(leads)
        print(f"\n2022 à 2024, {title} (T : jours d'anticipation) :")
        print(shown.to_string())


if __name__ == "__main__":
    main()
