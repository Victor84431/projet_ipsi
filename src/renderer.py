"""Déformation géométrique par grille de Coons + LUT UV (cv2.remap) et cache de rendu."""

from __future__ import annotations

import cv2
import numpy as np
import pygame

from src.config import MESH_TOTAL_U, MESH_TOTAL_V, MIN_CELL_SUB_U, MIN_CELL_SUB_V
from src.geometry import GridDict, evaluate_coons_cell


def _rasterize_triangle_uv(
    map_u: np.ndarray,
    map_v: np.ndarray,
    p0: tuple[float, float],
    p1: tuple[float, float],
    p2: tuple[float, float],
    uv0: tuple[float, float],
    uv1: tuple[float, float],
    uv2: tuple[float, float],
) -> None:
    """Remplit map_u et map_v à l'intérieur du triangle écran (p0, p1, p2) par barycentriques."""
    height, width = map_u.shape
    x0, y0 = p0
    x1, y1 = p1
    x2, y2 = p2

    min_x = max(0, int(min(x0, x1, x2)))
    max_x = min(width - 1, int(max(x0, x1, x2)) + 1)
    min_y = max(0, int(min(y0, y1, y2)))
    max_y = min(height - 1, int(max(y0, y1, y2)) + 1)
    if min_x > max_x or min_y > max_y:
        return

    denom = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
    if abs(denom) < 1e-6:
        return

    inv_d = 1.0 / denom
    dx = np.arange(min_x, max_x + 1, dtype=np.float32) + 0.5 - x2
    dy = np.arange(min_y, max_y + 1, dtype=np.float32) + 0.5 - y2

    w0 = (((y1 - y2) * dx)[None, :] + ((x2 - x1) * dy)[:, None]) * inv_d
    w1 = (((y2 - y0) * dx)[None, :] + ((x0 - x2) * dy)[:, None]) * inv_d
    w2 = 1.0 - w0 - w1

    inside = (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)
    if not inside.any():
        return

    roi_u = map_u[min_y : max_y + 1, min_x : max_x + 1]
    roi_v = map_v[min_y : max_y + 1, min_x : max_x + 1]
    w0_i = w0[inside]
    w1_i = w1[inside]
    w2_i = w2[inside]
    roi_u[inside] = w0_i * uv0[0] + w1_i * uv1[0] + w2_i * uv2[0]
    roi_v[inside] = w0_i * uv0[1] + w1_i * uv1[1] + w2_i * uv2[1]


def build_uv_maps(
    grid: GridDict,
    width: int,
    height: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Construit la table de correspondance (map_u, map_v) dans [0, 1]^2 (-1 hors anneau)."""
    rows = grid["rows"]
    cols = grid["cols"]
    row_v = grid["row_v"]
    col_u = grid["col_u"]

    sub_u = max(MIN_CELL_SUB_U, int(round(MESH_TOTAL_U / cols)))
    sub_v = max(MIN_CELL_SUB_V, int(round(MESH_TOTAL_V / max(1, rows - 1))))

    map_u = np.full((height, width), -1.0, dtype=np.float32)
    map_v = np.full((height, width), -1.0, dtype=np.float32)

    s_vals = np.linspace(0.0, 1.0, sub_u + 1, dtype=np.float32)
    t_vals = np.linspace(0.0, 1.0, sub_v + 1, dtype=np.float32)

    for r in range(rows - 1):
        v0 = row_v[r]
        v1 = row_v[r + 1]
        vv_col = v0 + t_vals * (v1 - v0)

        for c in range(cols):
            u0 = col_u[c]
            u1 = col_u[c + 1] if c + 1 < cols else 1.0
            uu_row = u0 + s_vals * (u1 - u0)

            patch = evaluate_coons_cell(grid, r, c, sub_u, sub_v)  # (sub_v+1, sub_u+1, 2)

            for iv in range(sub_v):
                va = float(vv_col[iv])
                vb = float(vv_col[iv + 1])
                for iu in range(sub_u):
                    ua = float(uu_row[iu])
                    ub = float(uu_row[iu + 1])

                    p00 = (float(patch[iv, iu, 0]), float(patch[iv, iu, 1]))
                    p10 = (float(patch[iv, iu + 1, 0]), float(patch[iv, iu + 1, 1]))
                    p11 = (float(patch[iv + 1, iu + 1, 0]), float(patch[iv + 1, iu + 1, 1]))
                    p01 = (float(patch[iv + 1, iu, 0]), float(patch[iv + 1, iu, 1]))

                    _rasterize_triangle_uv(map_u, map_v, p00, p10, p11, (ua, va), (ub, va), (ub, vb))
                    _rasterize_triangle_uv(map_u, map_v, p00, p11, p01, (ua, va), (ub, vb), (ua, vb))

    return map_u, map_v


def generate_donut_render(
    image_source: np.ndarray,
    grid: GridDict,
    width: int,
    height: int,
) -> np.ndarray:
    """Fonction utilitaire stateless : déforme image_source selon la grille 2D."""
    map_u, map_v = build_uv_maps(grid, width, height)
    h_img, w_img = image_source.shape[:2]
    valid = map_u >= 0.0
    # Miroir horizontal (1.0 - map_u) pour compenser la réflexion du miroir hémisphérique
    map_x = np.where(valid, (1.0 - map_u) * (w_img - 1), -1.0).astype(np.float32)
    map_y = np.where(valid, map_v * (h_img - 1), -1.0).astype(np.float32)
    return cv2.remap(
        image_source,
        map_x,
        map_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0),
    )


class DonutRenderer:
    """Gère le rendu Pygame avec double cache (LUT géométrique UV + surface rendue)."""

    def __init__(self, width: int, height: int) -> None:
        self.width = width
        self.height = height
        self._map_u: np.ndarray | None = None
        self._map_v: np.ndarray | None = None
        self._map_x: np.ndarray | None = None
        self._map_y: np.ndarray | None = None
        self._last_img_shape: tuple[int, int] | None = None
        self._cached_surface: pygame.Surface | None = None
        self._geometry_dirty: bool = True
        self._frame_dirty: bool = True

    def invalidate(self) -> None:
        """Invalide géométrie et surface (alias de compatibilité)."""
        self.invalidate_geometry()

    def invalidate_geometry(self) -> None:
        """Force le recalcul de la LUT UV et de la surface (après édition de la grille)."""
        self._geometry_dirty = True
        self._frame_dirty = True

    def invalidate_frame(self) -> None:
        """Force uniquement le remap de la frame (rapide pour la lecture vidéo)."""
        self._frame_dirty = True

    def _ensure_pixel_maps(self, grid: GridDict, img_shape: tuple[int, int]) -> None:
        if self._geometry_dirty or self._map_u is None or self._map_v is None:
            self._map_u, self._map_v = build_uv_maps(grid, self.width, self.height)
            self._geometry_dirty = False
            self._last_img_shape = None  # force le recalcul de map_x/map_y

        if self._last_img_shape != img_shape or self._map_x is None or self._map_y is None:
            h_img, w_img = img_shape
            valid = self._map_u >= 0.0
            # Effet miroir horizontal intégré dans la LUT
            self._map_x = np.where(valid, (1.0 - self._map_u) * (w_img - 1), -1.0).astype(
                np.float32
            )
            self._map_y = np.where(valid, self._map_v * (h_img - 1), -1.0).astype(np.float32)
            self._last_img_shape = img_shape

    def get_surface(self, image_bgr: np.ndarray, grid: GridDict) -> pygame.Surface:
        """Retourne la surface Pygame déformée (depuis le cache si rien n'a changé)."""
        img_shape = (image_bgr.shape[0], image_bgr.shape[1])
        if self._geometry_dirty or self._frame_dirty or self._cached_surface is None:
            self._ensure_pixel_maps(grid, img_shape)
            donut_bgr = cv2.remap(
                image_bgr,
                self._map_x,
                self._map_y,
                interpolation=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=(0, 0, 0),
            )
            donut_rgb = cv2.cvtColor(donut_bgr, cv2.COLOR_BGR2RGB)
            self._cached_surface = pygame.image.frombuffer(
                donut_rgb.tobytes(), (self.width, self.height), "RGB"
            )
            self._frame_dirty = False
        return self._cached_surface
