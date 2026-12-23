"""Télécharge les données des parcs éoliens depuis Zenodo.

Sources : Cubico Sustainable Investments, licence CC-BY-4.0
          Kelmarsh     https://zenodo.org/records/16807551
          Penmanshiel  https://zenodo.org/records/16807304

Exemples :
    python3 download_data.py                       # Kelmarsh (environ 3,7 Go)
    python3 download_data.py --farm penmanshiel    # Penmanshiel (environ 7,4 Go)
    python3 download_data.py --years 2021 2022     # certaines années seulement

Un fichier déjà téléchargé et intact n'est pas repris.
Un téléchargement interrompu reprend là où il s'est arrêté.
"""

import argparse
import hashlib
import json
import re
import sys
import urllib.error
import urllib.parse
import urllib.request

from early_warning.farms import FARMS, add_farm_argument

RECORD_URL = "https://zenodo.org/api/records/{record}"
FILE_URL = "https://zenodo.org/records/{record}/files/{name}?download=1"
HEADERS = {"User-Agent": "wind-turbine-early-warning/1.0"}
BLOCK = 1024 * 1024  # lecture par blocs de 1 Mo


def list_files(record_number):
    """Renvoie {nom: (taille en octets, somme MD5)} pour les fichiers du dépôt."""
    request = urllib.request.Request(RECORD_URL.format(record=record_number), headers=HEADERS)
    with urllib.request.urlopen(request, timeout=60) as response:
        record = json.load(response)
    return {
        f["key"]: (f["size"], f["checksum"].removeprefix("md5:"))
        for f in record["files"]
    }


def select_files(names, years):
    """Garde les archives SCADA des années voulues et les petits CSV."""
    selected = []
    for name in sorted(names):
        scada = re.match(r"[A-Za-z]+_SCADA_(\d{4})_", name)
        if scada and (not years or int(scada.group(1)) in years):
            selected.append(name)
        elif name.endswith(".csv"):
            selected.append(name)
    return selected


def md5(path):
    digest = hashlib.md5()
    with open(path, "rb") as f:
        while block := f.read(BLOCK):
            digest.update(block)
    return digest.hexdigest()


def download(record_number, name, size, checksum, folder):
    """Télécharge un fichier, puis vérifie sa somme MD5."""
    target = folder / name
    if target.exists() and target.stat().st_size == size and md5(target) == checksum:
        print(f"{name} : déjà présent")
        return

    # On écrit dans un fichier .part, renommé seulement une fois vérifié.
    partial = folder / (name + ".part")
    done = partial.stat().st_size if partial.exists() else 0
    if done > size:
        partial.unlink()
        done = 0

    if done < size:
        headers = dict(HEADERS)
        if done:
            headers["Range"] = f"bytes={done}-"
        request = urllib.request.Request(
            FILE_URL.format(record=record_number, name=urllib.parse.quote(name)), headers=headers)
        with urllib.request.urlopen(request, timeout=60) as response:
            # 206 : le serveur accepte la reprise. Sinon on repart de zéro.
            resume = response.status == 206
            if not resume:
                done = 0
            with open(partial, "ab" if resume else "wb") as f:
                while block := response.read(BLOCK):
                    f.write(block)
                    done += len(block)
                    print(f"\r{name} : {100 * done / size:5.1f} %", end="", flush=True)
        print()

    if md5(partial) != checksum:
        partial.unlink()
        raise RuntimeError(f"{name} : fichier corrompu, relancer le script")
    partial.replace(target)


def main():
    parser = argparse.ArgumentParser(description="Télécharge les données d'un parc.")
    parser.add_argument("--years", type=int, nargs="*", help="années voulues (toutes par défaut)")
    add_farm_argument(parser)
    args = parser.parse_args()

    farm = FARMS[args.farm]
    farm.raw.mkdir(parents=True, exist_ok=True)
    files = list_files(farm.record)
    selected = select_files(files, args.years)
    total = sum(files[name][0] for name in selected)
    print(f"{len(selected)} fichiers, {total / 1e9:.1f} Go au total")

    failures = 0
    for name in selected:
        try:
            download(farm.record, name, *files[name], farm.raw)
        except (urllib.error.URLError, OSError, RuntimeError) as error:
            print(f"\n{name} : échec ({error})")
            failures += 1
    if failures:
        sys.exit(f"{failures} fichier(s) manquant(s) : relancer la même commande.")


if __name__ == "__main__":
    main()
