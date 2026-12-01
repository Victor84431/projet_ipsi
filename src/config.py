"""Configuration globale et chemins dynamiques du projet."""

from __future__ import annotations

from pathlib import Path

# Racine du projet calculée dynamiquement (indépendant de la machine / OS)
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent

# Dossiers de données et médias par défaut
DATA_DIR: Path = PROJECT_ROOT / "data"
SOURCES_DIR: Path = PROJECT_ROOT / "sources"
DEFAULT_CALIBRATION_PATH: Path = DATA_DIR / "proj_points_screen.json"

# Extensions de médias prises en charge
IMAGE_EXTENSIONS: frozenset[str] = frozenset({".bmp", ".png", ".jpg", ".jpeg"})
VIDEO_EXTENSIONS: frozenset[str] = frozenset({".mp4"})
MEDIA_EXTENSIONS: frozenset[str] = IMAGE_EXTENSIONS | VIDEO_EXTENSIONS

# Paramètres de rendu et d'affichage
WINDOW_TITLE: str = "Projet IPSI - Projection Miroir Hémisphérique"
TARGET_FPS: int = 60
DEFAULT_VIDEO_INTERVAL_MS: int = 33
MESH_SAMPLES: int = 15
CURVE_PREVIEW_SAMPLES: int = 120
DEFAULT_WINDOWED_SIZE: tuple[int, int] = (1280, 720)
FORCE_1080_SIZE: tuple[int, int] = (1920, 1080)

# Palette UI (RGB / RGBA)
COLOR_BG = (0, 0, 0)
COLOR_BIG_OUTLINE = (40, 40, 40)
COLOR_SMALL_OUTLINE = (80, 80, 80)
COLOR_CURVE = (220, 30, 30)
COLOR_CONTROL_PT = (40, 120, 255)
COLOR_VERTEX_PT = (255, 220, 0)
COLOR_MANUAL_VERTEX_RING = (255, 140, 0)
COLOR_HINT_TEXT = (200, 200, 200)

COLOR_BTN_BG = (60, 60, 60)
COLOR_BTN_TEXT = (255, 255, 255)
COLOR_MEDIA_BTN_BG = (45, 50, 58, 185)
COLOR_MEDIA_BTN_BORDER = (185, 200, 220)

COLOR_PANEL_BG = (16, 19, 25, 232)
COLOR_PANEL_BORDER = (90, 100, 115)
COLOR_PANEL_TITLE = (245, 245, 245)
COLOR_FOLDER_BTN_BG = (55, 65, 78)
COLOR_LIST_BG = (10, 12, 16)
COLOR_LIST_ROW_ALT = (24, 28, 35)
COLOR_LIST_ROW_SELECTED = (55, 88, 125)
COLOR_LIST_TEXT = (235, 235, 235)
COLOR_STATUS_TEXT = (190, 205, 220)
