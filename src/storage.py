"""Persistance JSON de la calibration géométrique (masque de déformation)."""

from __future__ import annotations

import json
from pathlib import Path

from src.geometry import ShapeDict, normalize_loaded_shape


def save_calibration(path: Path, small_shape: ShapeDict, big_shape: ShapeDict) -> bool:
    """Sauvegarde les contours intérieur et extérieur dans un fichier JSON."""
    payload = {
        "version": 2,
        "small": small_shape,
        "big": big_shape,
    }
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as file:
            json.dump(payload, file, indent=2, ensure_ascii=False)
        print(f"[Calibration] Sauvegardée dans : {path}")
        return True
    except OSError as exc:
        print(f"[Calibration] Échec de la sauvegarde ({path}) : {exc}")
        return False


def load_calibration(path: Path) -> tuple[ShapeDict, ShapeDict] | None:
    """Charge et valide les deux formes de calibration depuis un fichier JSON."""
    if not path.is_file():
        print(f"[Calibration] Aucun fichier trouvé à : {path} (forme par défaut utilisée)")
        return None

    try:
        with path.open("r", encoding="utf-8") as file:
            raw = json.load(file)
        if "small" not in raw or "big" not in raw:
            print(f"[Calibration] Fichier incomplet ({path}) : clés 'small'/'big' manquantes.")
            return None

        small_shape = normalize_loaded_shape(raw["small"])
        big_shape = normalize_loaded_shape(raw["big"])
        print(f"[Calibration] Chargée depuis : {path}")
        return small_shape, big_shape
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
        print(f"[Calibration] Échec du chargement ({path}) : {exc}")
        return None
