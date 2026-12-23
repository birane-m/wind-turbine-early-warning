"""Détection non supervisée : reconstruire tous les signaux ensemble.

Le modèle apprend les liens habituels entre capteurs. Quand la machine sort de
ce fonctionnement, il reconstruit mal les signaux et l'erreur augmente.
"""

import warnings

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.exceptions import ConvergenceWarning
from sklearn.neural_network import MLPRegressor

EXPLAINED_VARIANCE = 0.90  # part de la variance gardée par l'ACP
SEED = 0


class TurbineScaler:
    """Centre et réduit chaque signal, séparément pour chaque éolienne.

    Les moyennes et écarts types viennent de l'apprentissage seulement.
    """

    def fit(self, table, signals):
        self.signals = list(signals)
        groups = table.groupby("turbine")[self.signals]
        self.mean, self.std = groups.mean(), groups.std()
        return self

    def transform(self, table):
        turbine = table["turbine"]
        mean = self.mean.loc[turbine].to_numpy()
        std = self.std.loc[turbine].to_numpy()
        return (table[self.signals].to_numpy() - mean) / std

    def to_units(self, values, table, signal):
        """Remet un écart réduit dans l'unité du signal (°C pour une température)."""
        return values * self.std.loc[table["turbine"], signal].to_numpy()


class Autoencoder:
    """Réseau qui recopie son entrée en passant par une couche étroite."""

    def __init__(self, n_components):
        self.network = MLPRegressor(
            hidden_layer_sizes=(16, n_components, 16), activation="tanh",
            alpha=0.001, batch_size=512, max_iter=30, random_state=SEED,
        )

    def fit(self, x):
        with warnings.catch_warnings():  # nombre de passes fixé d'avance
            warnings.simplefilter("ignore", ConvergenceWarning)
            self.network.fit(x, x)
        return self

    def reconstruct(self, x):
        return self.network.predict(x)


class PrincipalComponents:
    """ACP : l'équivalent linéaire de l'autoencodeur."""

    def __init__(self):
        self.pca = PCA(n_components=EXPLAINED_VARIANCE, svd_solver="full")

    def fit(self, x):
        self.pca.fit(x)
        return self

    def reconstruct(self, x):
        return self.pca.inverse_transform(self.pca.transform(x))


def reconstruction_errors(hourly, signals, target, train_end):
    """Erreurs de l'ACP et de l'autoencodeur, heure par heure.

    Pour chaque modèle, deux erreurs :
    *_all      écart quadratique moyen sur tous les signaux, sans unité
    *_bearing  écart de la température surveillée, en °C
    """
    complete = hourly.dropna(subset=signals)
    train = complete[complete["healthy"] & (complete["time"] < train_end)]
    scaler = TurbineScaler().fit(train, signals)
    x_train, x = scaler.transform(train), scaler.transform(complete)

    pca = PrincipalComponents().fit(x_train)
    n_components = pca.pca.n_components_
    # Même taille de couche étroite que l'ACP, pour une comparaison juste.
    models = {"pca": pca, "autoencoder": Autoencoder(n_components).fit(x_train)}

    table = complete[["time", "turbine", "running", "after_visit", "healthy"]].copy()
    position = signals.index(target)
    for name, model in models.items():
        gap = x - model.reconstruct(x)
        table[f"{name}_all"] = np.sqrt((gap ** 2).mean(axis=1))
        table[f"{name}_bearing"] = scaler.to_units(gap[:, position], complete, target)
    return table, n_components
