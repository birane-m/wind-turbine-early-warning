"""Modèles de comportement normal et choix de leurs réglages."""

import warnings
from itertools import product

import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import Lasso, Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

SEED = 0

# Validation croisée temporelle : on apprend toujours sur le passé.
# (fin de l'apprentissage, fin de la validation)
FOLDS = [("2017-01-01", "2018-01-01"), ("2018-01-01", "2019-01-01")]


def quadratic(model):
    """Modèle linéaire sur les variables, leurs carrés et leurs produits.

    La normalisation fait partie du modèle : elle est donc apprise sur
    l'apprentissage seulement.
    """
    return make_pipeline(
        StandardScaler(), PolynomialFeatures(2, include_bias=False), StandardScaler(), model
    )


def make_mean():
    return DummyRegressor()


def make_ridge(alpha):
    return quadratic(Ridge(alpha=alpha))


def make_lasso(alpha):
    # precompute : calcule une fois les produits entre variables, bien plus rapide
    # ici, car il y a beaucoup plus d'heures que de variables.
    return quadratic(Lasso(alpha=alpha, precompute=True, max_iter=5000, tol=1e-3))


def make_forest(min_samples_leaf):
    return RandomForestRegressor(
        n_estimators=100, min_samples_leaf=min_samples_leaf, max_features=0.5,
        n_jobs=-1, random_state=SEED,
    )


def make_boosting(max_leaf_nodes, learning_rate):
    # L'arrêt automatique de scikit-learn tire sa validation au hasard : on le coupe.
    return HistGradientBoostingRegressor(
        max_iter=300, learning_rate=learning_rate, max_leaf_nodes=max_leaf_nodes,
        min_samples_leaf=100, early_stopping=False, random_state=SEED,
    )


def make_perceptron(alpha):
    # 30 passes sur les données, nombre fixé d'avance : s'arrêter avant la
    # convergence complète limite aussi le surapprentissage.
    network = MLPRegressor(
        hidden_layer_sizes=(64, 32), alpha=alpha, batch_size=512, max_iter=30,
        random_state=SEED,
    )
    return TransformedTargetRegressor(
        make_pipeline(StandardScaler(), network), transformer=StandardScaler()
    )


# Pour chaque modèle : sa fabrique et les réglages essayés.
MODELS = {
    "mean": (make_mean, {}),
    "ridge": (make_ridge, {"alpha": [1, 100, 1000, 10000]}),
    "lasso": (make_lasso, {"alpha": [0.001, 0.01, 0.1]}),
    "random_forest": (make_forest, {"min_samples_leaf": [5, 20, 50]}),
    "gradient_boosting": (
        make_boosting, {"max_leaf_nodes": [7, 15, 31], "learning_rate": [0.03, 0.1]}),
    "perceptron": (make_perceptron, {"alpha": [0.001, 0.1, 1]}),
}


def fit(name, settings, x, y):
    make, _ = MODELS[name]
    with warnings.catch_warnings():
        if name == "perceptron":  # arrêt volontaire avant la convergence
            warnings.simplefilter("ignore", ConvergenceWarning)
        return make(**settings).fit(x, y)


def errors(truth, prediction):
    residual = np.asarray(truth) - np.asarray(prediction)
    return {"mae": np.abs(residual).mean(), "rmse": np.sqrt((residual ** 2).mean())}


def cross_validate(name, table, features, target):
    """Erreur de chaque réglage d'un modèle, moyenne des validations temporelles."""
    _, grid = MODELS[name]
    rows = []
    for values in product(*grid.values()):
        settings = dict(zip(grid, values))
        scores = []
        for train_end, valid_end in FOLDS:
            train = table[table["time"] < train_end]
            valid = table[(table["time"] >= train_end) & (table["time"] < valid_end)]
            model = fit(name, settings, train[features], train[target])
            scores.append(errors(valid[target], model.predict(valid[features])))
        rows.append({"model": name, "settings": settings, **pd.DataFrame(scores).mean()})
    return pd.DataFrame(rows)


def fit_best(name, table, features, target):
    """Choisit les réglages par validation croisée, puis réapprend sur toute la table."""
    scores = cross_validate(name, table, features, target)
    best = scores.loc[scores["mae"].idxmin()]
    return fit(name, best["settings"], table[features], table[target]), best
