"""Parcs étudiés : où trouver leurs données et où ranger les résultats."""

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Farm:
    name: str           # nom utilisé dans les fichiers publiés
    record: int         # numéro du dépôt Zenodo
    data: Path
    results: Path
    replacements: Path  # remplacements de roulement connus

    @property
    def raw(self):
        return self.data / "raw"

    @property
    def processed(self):
        return self.data / "processed"

    def archives(self):
        """Archives SCADA déjà téléchargées."""
        paths = sorted(self.raw.glob(f"{self.name}_SCADA_*.zip"))
        if not paths:
            raise SystemExit(f"Aucune archive dans {self.raw} : lancer d'abord download_data.py")
        return paths


FARMS = {
    "kelmarsh": Farm(
        name="Kelmarsh", record=16807551, data=Path("data"), results=Path("results"),
        replacements=Path("reference/bearing_replacements.csv"),
    ),
    "penmanshiel": Farm(
        name="Penmanshiel", record=16807304,
        data=Path("data/penmanshiel"), results=Path("results/penmanshiel"),
        replacements=Path("reference/penmanshiel_bearing_replacements.csv"),
    ),
}


def add_farm_argument(parser):
    parser.add_argument("--farm", choices=FARMS, default="kelmarsh",
                        help="parc étudié (kelmarsh par défaut)")
