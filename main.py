"""Point d'entrée du projet de projection sur miroir hémisphérique."""

from __future__ import annotations

import argparse
from pathlib import Path

from src import config
from src.app import ProjectionApp


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Calibration et projection d'images/vidéos sur miroir hémisphérique."
    )
    parser.add_argument(
        "--force-1080",
        action="store_true",
        help="Force la résolution d'affichage à 1920x1080.",
    )
    parser.add_argument(
        "--windowed",
        action="store_true",
        help="Lance l'application en mode fenêtré (pratique pour le debug).",
    )
    parser.add_argument(
        "--sources",
        type=Path,
        default=config.SOURCES_DIR,
        help="Dossier contenant les images/vidéos sources (défaut : ./sources).",
    )
    parser.add_argument(
        "--calibration",
        type=Path,
        default=config.DEFAULT_CALIBRATION_PATH,
        help="Fichier JSON de calibration (défaut : ./data/proj_points_screen.json).",
    )
    parser.add_argument(
        "--media",
        type=Path,
        default=None,
        help="Chemin ou nom d'un média spécifique à charger au démarrage.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    app = ProjectionApp(
        sources_dir=args.sources,
        calibration_path=args.calibration,
        initial_media=args.media,
        force_1080=args.force_1080,
        windowed=args.windowed,
    )
    app.run()


if __name__ == "__main__":
    main()
