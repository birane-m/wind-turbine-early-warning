"""Trace les figures du README à partir des résultats.

Exemple :
    python3 make_figures.py    # après evaluate_alerts.py, écrit dans figures

La figure de Penmanshiel n'est tracée que si evaluate_new_farm.py a été lancé.
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from early_warning.alerts import scores_by_turbine
from early_warning.farms import FARMS
from early_warning.features import TARGET
from early_warning.periods import MIN_VISIT_HOURS, find_visits
from evaluate_alerts import ALERTS_PER_YEAR, TEST, WINDOW_DAYS

MODEL = "ridge"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
KINDS = {"failure": "panne", "planned": "remplacement planifié", "ambiguous": "cas ambigu"}

plt.rcParams.update({
    "font.size": 11, "text.color": INK, "axes.labelcolor": MUTED,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": "#c4c4c4",
    "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
    "xtick.major.size": 0, "ytick.major.size": 0,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "axes.axisbelow": True,
})


def add_title(figure, title, subtitle):
    """Titre et sous-titre alignés à gauche, à distance fixe du haut."""
    height = figure.get_figheight()
    figure.text(0.02, 1 - 0.18 / height, title, fontsize=15, fontweight="bold", va="top")
    figure.text(0.02, 1 - 0.52 / height, subtitle, color=MUTED, va="top")


def plot_replacements(scores, threshold, cases):
    """Score de chaque éolienne autour du remplacement de son roulement."""
    cases = cases.sort_values("stop")
    figure, axes = plt.subplots(len(cases), 1, figsize=(10, 11), sharex=True, sharey=True)
    for axis, case in zip(axes, cases.itertuples()):
        score = scores[case.turbine]
        days = (score.index - case.stop).total_seconds() / 86400
        shown = (days >= -120) & (days <= 0)
        axis.plot(days[shown], score[shown], color=BLUE, lw=2)
        axis.axhline(threshold, color=MUTED, lw=1, ls=(0, (4, 3)))
        axis.axvline(0, color=INK, lw=1.2)
        axis.plot(-case.lead_days, threshold, "o", ms=9, color=ORANGE, mec="white", mew=1.5)
        lead = f"{case.lead_days:.1f}".replace(".", ",")
        axis.annotate(f"alerte {lead} jours avant", (-case.lead_days, threshold),
                      xytext=(-10, 12), textcoords="offset points", ha="right")
        axis.set_title(f"Éolienne {case.turbine} : {KINDS[case.kind]}, {case.stop:%d/%m/%Y}",
                       loc="left", fontsize=11, fontweight="bold")
    axes[0].text(-119, threshold + 0.3, "seuil", color=MUTED, va="bottom")
    axes[-1].set_xlim(-120, 3)
    axes[-1].set_xlabel("Jours avant l'arrêt")
    figure.supylabel("Score (°C)", color=MUTED, fontsize=11, x=0.012)
    add_title(figure, "Le roulement chauffe plus que prévu avant chaque remplacement",
              "Écart médian sur 14 jours entre température mesurée et attendue, "
              "moins le niveau habituel de l'éolienne")
    figure.subplots_adjust(left=0.075, right=0.98, top=0.905, bottom=0.05, hspace=0.32)
    return figure


def plot_new_farm(scores, threshold, cases, visits):
    """Score avant chaque remplacement de Penmanshiel, avec les longues visites."""
    figure, axes = plt.subplots(len(cases), 1, figsize=(10, 5.4), sharex=True, sharey=True)
    for axis, case in zip(axes, cases.sort_values("stop").itertuples()):
        score = scores[case.turbine]
        days = (score.index - case.stop).total_seconds() / 86400
        shown = (days >= -120) & (days <= 0)
        axis.plot(days[shown], score[shown], color=BLUE, lw=2)
        axis.axhline(threshold, color=MUTED, lw=1, ls=(0, (4, 3)))
        axis.axvline(0, color=INK, lw=1.2)
        own = visits[(visits["turbine"] == case.turbine) & (visits["hours"] >= MIN_VISIT_HOURS)]
        ends = (own["end"] - case.stop).dt.total_seconds() / 86400
        ends = ends[(ends >= -120) & (ends < 0)]
        axis.plot(ends, [0.06] * len(ends), "^", ms=9, color=AQUA, mec="white", mew=1.2,
                  transform=axis.get_xaxis_transform())
        if pd.isna(case.lead_days):
            result = "aucune alerte"
        else:
            result = f"alerte {case.lead_days:.1f} jours avant".replace(".", ",")
            axis.plot(-case.lead_days, threshold, "o", ms=9, color=ORANGE, mec="white", mew=1.5)
        axis.set_title(f"Éolienne {case.turbine} : {KINDS[case.kind]}, {case.stop:%d/%m/%Y}, {result}",
                       loc="left", fontsize=11, fontweight="bold")
    axes[-1].set_xlim(-120, 3)
    axes[-1].set_xlabel("Jours avant l'arrêt")
    figure.supylabel("Score (°C)", color=MUTED, fontsize=11, x=0.012)
    add_title(figure, "À Penmanshiel, un remplacement sur deux est signalé",
              "Même méthode et même seuil qu'à Kelmarsh (tirets). "
              "Triangles : fin d'une visite de plus de 4 heures.")
    figure.subplots_adjust(left=0.075, right=0.98, top=0.80, bottom=0.1, hspace=0.35)
    return figure


def make_new_farm(farm):
    predictions = pd.read_parquet(farm.processed / "predictions.parquet")
    events = pd.read_parquet(farm.processed / "events.parquet")
    summary = pd.read_csv(farm.results / "alert_summary.csv")
    cases = pd.read_csv(farm.results / "alert_cases.csv", parse_dates=["stop"])

    def main_result(table):
        return table[(table["model"] == MODEL) & ~table["skip_visits"]
                     & (table["origin"] == "transferred")]

    scores = scores_by_turbine(predictions, predictions[TARGET] - predictions[MODEL],
                               WINDOW_DAYS, baseline=True, skip_visits=False)
    return plot_new_farm(scores, main_result(summary)["threshold"].iloc[0],
                         main_result(cases), find_visits(events))


def plot_all_turbines(scores, threshold, cases, false_alarms):
    """Score des six éoliennes sur les années de réglage et de test."""
    figure, axes = plt.subplots(len(scores), 1, figsize=(10, 10.5), sharex=True, sharey=True)
    start, end = pd.Timestamp("2019-01-01"), pd.Timestamp(TEST[1])
    for axis, (turbine, score) in zip(axes, scores.items()):
        # Moyenne par jour : la ligne s'interrompt quand les données manquent.
        daily = score[(score.index >= start) & (score.index < end)].resample("1D").mean()
        axis.plot(daily.index, daily, color=BLUE, lw=1.5)
        axis.axhline(threshold, color=MUTED, lw=1, ls=(0, (4, 3)))
        for alarm in false_alarms[false_alarms["turbine"] == turbine].itertuples():
            axis.axvspan(alarm.start, alarm.end, color=ORANGE, alpha=0.3, lw=0)
        for case in cases[cases["turbine"] == turbine].itertuples():
            axis.axvline(case.stop, color=INK, lw=1.5)
        axis.axvline(pd.Timestamp(TEST[0]), color="#9c9c9c", lw=1, ls=":")
        axis.set_title(f"Éolienne {turbine}", loc="left", fontsize=11, fontweight="bold")
    axes[-1].set_xlim(start, end)
    top = axes[0].get_ylim()[1]
    axes[0].text(pd.Timestamp("2021-12-20"), top * 0.8, "réglage du seuil", color=MUTED, ha="right")
    axes[0].text(pd.Timestamp("2022-12-20"), top * 0.8, "test", color=MUTED, ha="right")
    figure.supylabel("Score (°C)", color=MUTED, fontsize=11, x=0.012)
    add_title(figure, "Six éoliennes, cinq remplacements et des fausses alarmes",
              "Trait noir : arrêt pour remplacement du roulement. "
              "Zone orange : fausse alarme pendant le test. Tirets : seuil.")
    figure.subplots_adjust(left=0.075, right=0.98, top=0.895, bottom=0.04, hspace=0.38)
    return figure


def plot_tradeoff(tradeoff):
    """Cas détectés selon le nombre de fausses alarmes, pour trois méthodes."""
    # Pour chaque méthode : couleur, nom, position du nom par rapport au dernier point.
    styles = {
        "mean": (AQUA, "Sans modèle", (6, 8)),
        "autoencoder_all": (ORANGE, "Autoencodeur,\ntous les signaux", (-8, -40)),
        "ridge": (BLUE, "Ridge", (6, 8)),
    }
    figure, axis = plt.subplots(figsize=(10, 5.2))
    for model, (color, name, offset) in styles.items():
        rows = tradeoff[(tradeoff["model"] == model) & ~tradeoff["skip_visits"]]
        rows = rows.sort_values(["false_alarms_per_turbine_year", "detected"])
        x, y = rows["false_alarms_per_turbine_year"], rows["detected"]
        axis.plot(x, y, "-o", color=color, lw=2, ms=8, mec="white", mew=1.5, label=name.replace("\n", " "))
        chosen = rows[rows["budget"] == ALERTS_PER_YEAR]
        axis.plot(chosen["false_alarms_per_turbine_year"], chosen["detected"], "o", ms=15,
                  mfc="none", mec=INK, mew=1.5,
                  label="Budget retenu" if model == "ridge" else None)
        axis.annotate(name, (x.iloc[-1], y.iloc[-1]), xytext=offset, textcoords="offset points",
                      ha="right" if offset[0] < 0 else "left")
    axis.set_ylim(0, 5.6)
    axis.set_xlim(0, None)
    axis.set_yticks(range(6))
    axis.set_xlabel("Fausses alarmes par éolienne et par an, sur 2022 à 2024")
    axis.set_ylabel("Remplacements détectés sur 5")
    axis.legend(loc="lower right", frameon=False)
    add_title(figure, "Le modèle ciblé détecte tout avec moins de fausses alarmes",
              "Chaque point correspond à un budget d'alertes fixé sur 2019 à 2021. "
              "Cercle noir : budget retenu.")
    figure.subplots_adjust(left=0.07, right=0.98, top=0.82, bottom=0.12)
    return figure


def make_all(predictions, results, folder):
    summary = pd.read_csv(results / "alert_summary.csv")
    cases = pd.read_csv(results / "alert_cases.csv", parse_dates=["stop"])
    false_alarms = pd.read_csv(results / "alert_false_alarms.csv", parse_dates=["start", "end"])

    def main_result(table):
        return table[(table["model"] == MODEL) & ~table["skip_visits"]]

    threshold = main_result(summary)["threshold"].iloc[0]
    scores = scores_by_turbine(predictions, predictions[TARGET] - predictions[MODEL],
                               WINDOW_DAYS, baseline=True, skip_visits=False)
    figures = {
        "bearing_replacements": plot_replacements(scores, threshold, main_result(cases)),
        "all_turbines": plot_all_turbines(
            scores, threshold, main_result(cases), main_result(false_alarms)),
        "tradeoff": plot_tradeoff(pd.read_csv(results / "alert_tradeoff.csv")),
    }
    folder.mkdir(exist_ok=True)
    for name, figure in figures.items():
        figure.savefig(folder / f"{name}.png", dpi=130)
        plt.close(figure)
        print(folder / f"{name}.png")


def main():
    parser = argparse.ArgumentParser(description="Trace les figures.")
    parser.add_argument("--data", type=Path, default=Path("data/processed"))
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--figures", type=Path, default=Path("figures"))
    args = parser.parse_args()
    make_all(pd.read_parquet(args.data / "predictions.parquet"), args.results, args.figures)

    new_farm = FARMS["penmanshiel"]
    if (new_farm.results / "alert_summary.csv").exists():
        make_new_farm(new_farm).savefig(args.figures / "penmanshiel.png", dpi=130)
        print(args.figures / "penmanshiel.png")


if __name__ == "__main__":
    main()
