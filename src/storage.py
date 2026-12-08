"""Persistance JSON de la calibration géométrique (grille 2D v3 + rétrocompatibilité v1/v2)."""

from __future__ import annotations

import json
from pathlib import Path

from src.geometry import GridDict, grid_from_legacy_shapes, normalize_loaded_grid


def save_calibration(path: Path, grid: GridDict) -> bool:
    """Sauvegarde la grille de calibration (lignes H et V) dans un fichier JSON v3."""
    payload = {
        "version": 3,
        "grid": grid,
    }
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as file:
            json.dump(payload, file, indent=2, ensure_ascii=False)
        print(
            f"[Calibration] Sauvegardée ({grid['rows']} lignes H x {grid['cols']} lignes V) : {path}"
        )
        return True
    except OSError as exc:
        print(f"[Calibration] Échec de la sauvegarde ({path}) : {exc}")
        return False


def load_calibration(path: Path) -> GridDict | None:
    """Charge une grille v3, ou migre automatiquement un ancien fichier v1/v2 (small/big)."""
    if not path.is_file():
        print(f"[Calibration] Aucun fichier trouvé à : {path} (grille par défaut utilisée)")
        return None

    try:
        with path.open("r", encoding="utf-8") as file:
            raw = json.load(file)

        if "grid" in raw:
            grid = normalize_loaded_grid(raw["grid"])
            print(
                f"[Calibration] Grille v3 chargée ({grid['rows']} H x {grid['cols']} V) : {path}"
            )
            return grid

        if "small" in raw and "big" in raw:
            grid = grid_from_legacy_shapes(raw["small"], raw["big"])
            print(
                f"[Calibration] Ancien fichier migré en grille ({grid['rows']} H x {grid['cols']} V) : {path}"
            )
            return grid

        print(f"[Calibration] Format non reconnu ({path}).")
        return None
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
        print(f"[Calibration] Échec du chargement ({path}) : {exc}")
        return None
