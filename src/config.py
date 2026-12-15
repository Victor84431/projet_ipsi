"""Configuration globale et chemins dynamiques du projet."""

from __future__ import annotations

from pathlib import Path

# Racine du projet calculée dynamiquement (indépendant de la machine / OS)
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent

# Dossiers de données, calibrations et médias par défaut
DATA_DIR: Path = PROJECT_ROOT / "data"
CALIBRATIONS_DIR: Path = DATA_DIR / "calibrations"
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
TOAST_DURATION_MS: int = 3000
MESH_TOTAL_U: int = 64
MESH_TOTAL_V: int = 24
MIN_CELL_SUB_U: int = 4
MIN_CELL_SUB_V: int = 3
CURVE_PREVIEW_SAMPLES: int = 40
DEFAULT_WINDOWED_SIZE: tuple[int, int] = (1280, 720)
FORCE_1080_SIZE: tuple[int, int] = (1920, 1080)

# Limites de la grille de calibration et de translation des points de contrôle
MIN_HORIZONTAL_LINES: int = 2
MIN_VERTICAL_LINES: int = 3
CONTROL_T_MIN: float = 0.08
CONTROL_T_MAX: float = 0.92

# Palette UI (RGB / RGBA)
COLOR_BG = (0, 0, 0)
COLOR_H_OUTLINE = (55, 55, 55)
COLOR_V_OUTLINE = (45, 65, 70)
COLOR_H_CURVE = (220, 45, 45)
COLOR_V_CURVE = (40, 195, 130)
COLOR_H_CONTROL_PT = (40, 120, 255)
COLOR_V_CONTROL_PT = (0, 210, 200)
COLOR_VERTEX_PT = (255, 220, 0)
COLOR_MANUAL_VERTEX_RING = (255, 140, 0)
COLOR_SELECTED_RING = (255, 255, 255)
COLOR_HINT_TEXT = (200, 200, 200)

COLOR_BTN_BG = (60, 60, 60)
COLOR_BTN_ACCENT_BG = (45, 95, 75)
COLOR_BTN_WARN_BG = (110, 65, 45)
COLOR_BTN_DISABLED_BG = (38, 38, 38)
COLOR_BTN_TEXT = (255, 255, 255)
COLOR_BTN_DISABLED_TEXT = (125, 125, 125)
COLOR_BADGE_BG = (32, 36, 44)
COLOR_BADGE_BORDER = (90, 100, 115)
COLOR_MEDIA_BTN_BG = (45, 50, 58, 185)
COLOR_MEDIA_BTN_BORDER = (185, 200, 220)
COLOR_MEDIA_BTN_ACTIVE_BG = (55, 88, 125, 220)

COLOR_PANEL_BG = (16, 19, 25, 232)
COLOR_PANEL_BORDER = (90, 100, 115)
COLOR_PANEL_TITLE = (245, 245, 245)
COLOR_FOLDER_BTN_BG = (55, 65, 78)
COLOR_LIST_BG = (10, 12, 16)
COLOR_LIST_ROW_ALT = (24, 28, 35)
COLOR_LIST_ROW_SELECTED = (55, 88, 125)
COLOR_LIST_TEXT = (235, 235, 235)
COLOR_STATUS_TEXT = (190, 205, 220)
COLOR_TOAST_BG = (22, 30, 40, 225)
COLOR_TOAST_BORDER = (100, 165, 210)
COLOR_TOAST_TEXT = (240, 248, 255)
