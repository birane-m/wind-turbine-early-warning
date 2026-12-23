# Détecter l'usure d'un roulement d'éolienne avant l'arrêt

Un roulement qui s'use chauffe plus que prévu. Ce projet apprend la température normale du roulement arrière de la génératrice sur des éoliennes réelles, puis déclenche une alerte quand l'écart entre la mesure et la prédiction devient durable.

- **Kelmarsh, 6 éoliennes :** les cinq remplacements de roulement connus sont signalés, 25 jours à l'avance en médiane, avec environ une fausse alarme par éolienne et par an.
- **Penmanshiel, 14 éoliennes, sans nouveau réglage :** le taux de fausses alarmes reste comparable, mais un seul des deux remplacements est signalé.

Les deux tests portent sur 2022 à 2024.

![Score d'anomalie avant les cinq remplacements de Kelmarsh](figures/bearing_replacements.png)

## Le problème

Une panne de roulement peut immobiliser une éolienne plusieurs semaines : à Kelmarsh, l'éolienne 4 est restée arrêtée du 8 février au 11 mars 2022. Prévenir l'exploitant assez tôt lui permet de commander la pièce et de choisir la date d'intervention.

La température brute ne suffit pas, car elle dépend surtout du vent, de la charge et du temps qu'il fait. Il faut donc la comparer à ce qu'elle devrait être dans les mêmes conditions.

## Les données

Les données publiques de deux parcs britanniques couvrent 2016 à 2024 : une ligne de mesures toutes les 10 minutes par éolienne, et un journal des arrêts, des alarmes et des commentaires de maintenance.

| Parc | Éoliennes | Lignes de mesures | Événements | Remplacements connus |
|---|---|---|---|---|
| Kelmarsh | 6 Senvion MM92 | 2,8 millions | 503 470 | 5 |
| Penmanshiel | 14 Senvion MM82 | 5,8 millions | 1 056 488 | 2 |

La méthode a été mise au point sur Kelmarsh. Penmanshiel sert seulement à la vérifier.

Les remplacements du roulement arrière viennent des commentaires des techniciens. Ils sont listés avec leur preuve dans le dossier [`reference/`](reference).

## La méthode

1. **Nettoyage.** Les horodatages répétés sont fusionnés, les valeurs impossibles retirées et les trous conservés sur une grille régulière.
2. **Périodes saines.** Les arrêts, les reprises et les jours qui suivent une longue intervention sont exclus de l'apprentissage.
3. **Température normale.** Un modèle prédit la température du roulement, heure par heure, à partir du vent, de la puissance, de la vitesse du rotor et de la température extérieure. Il utilise aussi leurs moyennes sur 3 à 24 heures (sauf pour le vent), car le roulement chauffe lentement. Aucune autre température interne n'est utilisée : elle pourrait masquer l'usure.
4. **Alerte.** Le score est l'écart médian sur 14 jours, moins le niveau habituel de l'éolienne. Une alerte se déclenche quand il dépasse un seuil.

Le découpage est strictement temporel :

| Années | Usage |
|---|---|
| 2016 à 2018 | apprentissage et choix des réglages, par validation croisée temporelle |
| 2019 à 2021 | choix du seuil, avec un budget d'une alerte par éolienne et par an |
| 2022 à 2024 | test |

## Les résultats à Kelmarsh

### Prédire la température normale

Erreur absolue moyenne sur les heures saines, en °C :

| Modèle | Validation croisée | 2019 à 2021 | 2022 à 2024 |
|---|---|---|---|
| Moyenne simple | 2,81 | 2,86 | 2,89 |
| Lasso | 0,89 | 1,18 | 1,45 |
| Ridge | 0,88 | 1,18 | 1,45 |
| Forêt aléatoire | 0,94 | 1,19 | 1,44 |
| Gradient boosting | 0,88 | 1,17 | 1,43 |
| Perceptron | 0,88 | 1,18 | 1,44 |

Les modèles se valent. La ridge, avec les carrés et les produits des variables, est retenue car c'est l'un des plus simples à expliquer. L'erreur augmente avec les années : le fonctionnement des machines évolue.

### Détecter les remplacements

Un remplacement est détecté si une alerte est active dans les 14 jours qui précèdent l'arrêt.

| Méthode | Détectés | Anticipation médiane | Fausses alarmes par éolienne et par an |
|---|---|---|---|
| **Ridge** | **5 sur 5** | **25 jours** | **0,97** |
| Perceptron | 5 sur 5 | 25 jours | 1,09 |
| Autoencodeur, erreur sur le roulement | 5 sur 5 | 25 jours | 1,09 |
| ACP, erreur sur le roulement | 5 sur 5 | 25 jours | 1,27 |
| Température moins sa moyenne, sans modèle | 4 sur 5 | 22 jours | 0,60 |
| ACP, erreur sur les 19 signaux | 3 sur 5 | 21 jours | 0,66 |
| Autoencodeur, erreur sur les 19 signaux | 3 sur 5 | 21 jours | 0,48 |

L'anticipation médiane est calculée sur les cas détectés.

- **Savoir quelle pièce surveiller compte plus que le choix de l'algorithme.** Les quatre méthodes centrées sur le roulement trouvent les cinq cas. Celles qui surveillent tous les signaux à la fois ratent les éoliennes 1 et 4 : l'échauffement d'une seule pièce s'y dilue.
- **Le résultat ne vient pas du hasard.** Avec les alertes de la ridge, une date quelconque, loin de tout remplacement, serait « détectée » dans 15 % des cas.

![Remplacements détectés selon les fausses alarmes](figures/tradeoff.png)

Le notebook [`from_signal_to_alert.ipynb`](notebooks/from_signal_to_alert.ipynb) suit le cas de l'éolienne 3 pas à pas, du signal brut à l'alerte.

### L'effet des entretiens

Les longues interventions sur place font souvent monter la température quelques jours. Ignorer les cinq jours qui suivent chaque visite de plus de 4 heures donne, avec la ridge :

| Éolienne | Type | Arrêt | Anticipation | En ignorant l'après-visite |
|---|---|---|---|---|
| 4 | panne | 08/02/2022 | 7,5 jours | 7,5 jours |
| 1 | planifié | 20/06/2022 | 53,4 jours | 44,8 jours |
| 2 | panne | 20/11/2022 | 23,5 jours | 9,5 jours |
| 3 | planifié | 25/05/2023 | 25,0 jours | 25,0 jours |
| 6 | ambigu | 31/08/2024 | 37,1 jours | 37,2 jours |

Les cinq cas restent détectés et le nombre de fausses alarmes ne change pas. Pour l'éolienne 2, une partie de l'anticipation tient donc à la hausse apparue pendant l'entretien d'octobre 2022.

### Toute la période

![Score des six éoliennes de 2019 à 2024](figures/all_turbines.png)

Une alerte qui touche les 90 jours précédant un arrêt est rattachée au remplacement et n'est pas comptée comme fausse. C'est le cas de la hausse de l'éolienne 2 au printemps 2022. Certaines fausses alarmes, comme celle de l'éolienne 3 en 2022, pourraient aussi signaler une usure réelle que le journal ne mentionne pas.

## Un second parc, sans nouveau réglage

La même méthode est appliquée à Penmanshiel. Seul le modèle de température est réappris sur ce parc, car les machines sont différentes. Le seuil reste celui de Kelmarsh, 1,5 °C. La liste des cas et le script ont été [publiés avant le calcul des résultats](https://github.com/birane-m/wind-turbine-early-warning/commit/3dcaac7f15413c8e3ea71347c506267bd41751ed).

| Ridge, seuil de 1,5 °C | Kelmarsh | Penmanshiel |
|---|---|---|
| Remplacements signalés | 5 sur 5 | 1 sur 2 |
| En ignorant l'après-visite | 5 sur 5 | 0 sur 2 |
| Fausses alarmes par éolienne et par an | 0,97 | 0,85 |
| Date quelconque « détectée » | 15 % | 4 % |
| Erreur moyenne de 2022 à 2024 | 1,45 °C | 1,00 °C |

À Penmanshiel, les fausses alarmes sont rapportées aux jours réellement mesurés, car les données de 2024 manquent pour neuf éoliennes.

![Score avant les deux remplacements de Penmanshiel](figures/penmanshiel.png)

- **Le seuil et le taux de fausses alarmes se transfèrent.** Recalculé sur ce parc, le seuil serait de 1,75 °C et donnerait les mêmes détections.
- **La détection de l'éolienne 4 est fragile.** Le score monte juste après un entretien de deux jours et repasse sous le seuil avant l'arrêt. Cinq autres éoliennes ont eu une fausse alarme dans les deux semaines qui ont suivi la même campagne d'entretien.
- **L'éolienne 12 n'est pas signalée.** Son score ne dépasse guère 0,5 °C. Ce remplacement était planifié : il a pu être décidé sur un autre signe que la température, ou avant que le roulement ne chauffe.

Ce second test montre que la règle ne se dérègle pas sur d'autres machines, mais pas qu'elle y détecte l'usure de façon fiable.

## Les limites

- **Sept cas sur deux parcs.** C'est trop peu pour départager finement les méthodes ou estimer un vrai taux de détection.
- **L'entretien et l'usure se confondent parfois.** Les deux font monter la température, et le score seul ne les distingue pas.
- **Tous les cas ne sont pas des pannes.** Quatre remplacements sur sept étaient planifiés. À Kelmarsh, l'éolienne 6 s'est d'abord arrêtée pour un capteur de vitesse, et le roulement n'est cité que quatre jours plus tard.
- **La panne la plus longue est vue tard.** L'éolienne 4 de Kelmarsh n'est signalée que 7,5 jours avant l'arrêt.
- **Le journal est incomplet.** Aucun commentaire de maintenance n'apparaît avant 2022 : un remplacement plus ancien a pu passer inaperçu.
- **Le test de Kelmarsh n'est pas totalement aveugle.** Une première exploration couvrait toutes les années. Le seuil a ensuite été choisi sur 2019 à 2021 seulement, mais une erreur dans le regroupement des alertes a été corrigée après la première évaluation.

## Reproduire les résultats

Il faut Python 3.12 ou plus récent et environ 4 Go d'espace pour Kelmarsh, 8 Go de plus pour Penmanshiel. Aucune carte graphique n'est nécessaire.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python3 download_data.py          # données brutes depuis Zenodo (3,7 Go)
python3 build_dataset.py          # tables en Parquet
python3 train_models.py           # modèles de température normale
python3 train_reconstruction.py   # ACP et autoencodeur
python3 evaluate_alerts.py        # seuils, détections et fausses alarmes
python3 make_figures.py           # figures

# Second parc
python3 download_data.py --farm penmanshiel    # 7,4 Go
python3 build_dataset.py --farm penmanshiel
python3 evaluate_new_farm.py
python3 make_figures.py

python3 -m pytest                 # tests, sans les données
```

| Dossier | Contenu |
|---|---|
| `early_warning/` | chargement, périodes saines, variables, modèles, alertes et évaluation |
| `reference/` | remplacements de roulement connus |
| `results/` | erreurs, alertes et anticipation, en CSV |
| `figures/` | figures de cette page |
| `notebooks/` | un cas détaillé, du signal brut à l'alerte |
| `tests/` | tests automatiques sur des données fabriquées |

## Sources

- **Données :** Plumley, C. et Takeuchi, R. (2025). *Kelmarsh wind farm data*, version 4, [doi.org/10.5281/zenodo.16807551](https://doi.org/10.5281/zenodo.16807551), et *Penmanshiel wind farm data*, version 3, [doi.org/10.5281/zenodo.16807304](https://doi.org/10.5281/zenodo.16807304). Zenodo, licence CC BY 4.0. Les données sont nettoyées et agrégées ici.
- **Travail proche :** Tartt, K., Kazemi-Amiri, A. M., Nejad, A. R. et al. (2025). [*On confidence interval-based anomaly detection approach for temperature predictions of wind turbine drivetrains to assist in lifetime extension assessment*](https://doi.org/10.1007/s10010-025-00791-5). Forschung im Ingenieurwesen, 89, 57. L'article étudie le même roulement à Kelmarsh jusqu'en 2022.

Projet de Papa Birane Mbengue, élève ingénieur en informatique à Sup Galilée. Code sous licence [MIT](LICENSE).
