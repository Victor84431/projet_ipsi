"""Persistance JSON des calibrations (horodatées, chargement, défaut et rétrocompatibilité)."""

from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
import re

from src.geometry import GridDict, grid_from_legacy_shapes, normalize_loaded_grid

TIMESTAMP_FILENAME_RE = re.compile(
    r"^calibration_(\d{4}-\d{2}-\d{2})_(\d{2})-(\d{2})-(\d{2})(?:_(\d+))?\.json$"
)


def make_timestamped_calibration_path(
    calibrations_dir: Path,
    now: datetime | None = None,
) -> Path:
    """Construit un nom de fichier unique horodaté (calibration_YYYY-MM-DD_HH-MM-SS.json)."""
    dt = now or datetime.now()
    base = f"calibration_{dt.strftime('%Y-%m-%d_%H-%M-%S')}"
    candidate = calibrations_dir / f"{base}.json"
    suffix = 1
    while candidate.exists():
        candidate = calibrations_dir / f"{base}_{suffix:02d}.json"
        suffix += 1
    return candidate


def format_calibration_label(path: Path) -> str:
    """Formate le nom d'une calibration horodatée pour l'affichage dans la liste."""
    match = TIMESTAMP_FILENAME_RE.match(path.name)
    if match:
        date_part, hh, mm, ss, seq = match.groups()
        label = f"{date_part}  {hh}:{mm}:{ss}"
        return f"{label} (#{seq})" if seq else label
    return path.stem


def list_calibration_files(calibrations_dir: Path) -> list[Path]:
    """Liste les calibrations JSON sauvegardées, triées de la plus récente à la plus ancienne."""
    if not calibrations_dir.is_dir():
        return []
    return sorted(
        (
            entry
            for entry in calibrations_dir.iterdir()
            if entry.is_file() and entry.suffix.lower() == ".json"
        ),
        key=lambda p: p.name.casefold(),
        reverse=True,
    )


def save_calibration(
    path: Path,
    grid: GridDict,
    *,
    saved_at: datetime | None = None,
) -> bool:
    """Sauvegarde la grille de calibration (lignes H et V) dans un fichier JSON v3."""
    dt = saved_at or datetime.now()
    payload = {
        "version": 3,
        "saved_at": dt.isoformat(timespec="seconds"),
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


class CalibrationManager:
    """Gère les calibrations horodatées sauvegardées et la calibration par défaut."""

    def __init__(self, default_path: Path, calibrations_dir: Path | None = None) -> None:
        self.default_path: Path = default_path
        self.calibrations_dir: Path = (
            calibrations_dir if calibrations_dir is not None else default_path.parent / "calibrations"
        )
        self.files: list[Path] = []
        self.selected_index: int = -1
        self.current_path: Path | None = None
        self.status: str = ""
        self.refresh()

    def has_default(self) -> bool:
        """Indique si une calibration par défaut personnalisée est enregistrée sur disque."""
        return self.default_path.is_file()

    def refresh(self) -> list[Path]:
        """Actualise la liste des calibrations horodatées disponibles."""
        self.files = list_calibration_files(self.calibrations_dir)
        self.selected_index = self._find_index(self.current_path)
        self.status = (
            f"{len(self.files)} calibration(s) sauvegardée(s)"
            if self.files
            else "Aucune calibration horodatée"
        )
        return self.files

    def save_timestamped(self, grid: GridDict, now: datetime | None = None) -> Path | None:
        """Enregistre la grille dans un nouveau fichier nommé par la date et l'heure."""
        dt = now or datetime.now()
        target = make_timestamped_calibration_path(self.calibrations_dir, now=dt)
        if not save_calibration(target, grid, saved_at=dt):
            self.status = "Échec de la sauvegarde"
            return None

        self.current_path = target
        self.refresh()
        self.status = f"Sauvegardée : {format_calibration_label(target)}"
        return target

    def save_as_default(self, grid: GridDict) -> bool:
        """Définit la grille courante comme calibration par défaut."""
        if not save_calibration(self.default_path, grid):
            self.status = "Échec : définir par défaut"
            return False
        self.status = "Calibration définie par défaut"
        return True

    def load_default(self) -> GridDict | None:
        """Charge la calibration par défaut si elle existe."""
        grid = load_calibration(self.default_path)
        if grid is not None:
            self.current_path = None
            self.selected_index = -1
            self.status = "Calibration par défaut chargée"
        return grid

    def load_index(self, index: int) -> GridDict | None:
        """Charge la calibration située à l'index donné dans la liste."""
        if not (0 <= index < len(self.files)):
            return None
        path = self.files[index]
        grid = load_calibration(path)
        if grid is None:
            self.status = f"Erreur lecture : {path.name}"
            return None
        self.current_path = path
        self.selected_index = index
        self.status = f"Chargée : {format_calibration_label(path)}"
        return grid

    def _find_index(self, path: Path | None) -> int:
        if path is None:
            return -1
        target = path.resolve()
        for idx, candidate in enumerate(self.files):
            if candidate.resolve() == target:
                return idx
        return -1
