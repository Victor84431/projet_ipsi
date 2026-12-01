"""Déformation géométrique (warping en anneau/donut) et gestion du cache de rendu."""

from __future__ import annotations

import cv2
import numpy as np
import pygame

from src.config import MESH_SAMPLES
from src.geometry import ShapeDict, resample_closed_loop, sample_shape


def warp_triangle(
    img: np.ndarray,
    src_tri: tuple[tuple[float, float], ...],
    dst_tri: tuple[tuple[float, float], ...],
    canvas: np.ndarray,
) -> None:
    """Projette un triangle source vers un triangle destination par transformation affine."""
    dst_tri_np = np.array(dst_tri, dtype=np.float32)
    x, y, w, h = cv2.boundingRect(np.array([dst_tri_np], dtype=np.int32))
    if w <= 0 or h <= 0:
        return

    h_canv, w_canv = canvas.shape[:2]
    if x < 0 or y < 0 or x + w > w_canv or y + h > h_canv:
        x1, y1 = max(0, x), max(0, y)
        x2, y2 = min(w_canv, x + w), min(h_canv, y + h)
        w, h = x2 - x1, y2 - y1
        if w <= 0 or h <= 0:
            return
        dst_tri_cropped = np.array([(p[0] - x1, p[1] - y1) for p in dst_tri], dtype=np.float32)
        x, y = x1, y1
    else:
        dst_tri_cropped = np.array([(p[0] - x, p[1] - y) for p in dst_tri], dtype=np.float32)

    src_tri_np = np.array(src_tri, dtype=np.float32)

    # Évite une matrice singulière si un triangle est dégénéré (aire nulle)
    src_area = abs(np.cross(src_tri_np[1] - src_tri_np[0], src_tri_np[2] - src_tri_np[0]))
    dst_area = abs(
        np.cross(dst_tri_cropped[1] - dst_tri_cropped[0], dst_tri_cropped[2] - dst_tri_cropped[0])
    )
    if src_area < 1e-6 or dst_area < 1e-6:
        return

    matrix = cv2.getAffineTransform(src_tri_np, dst_tri_cropped)
    warped_cropped = cv2.warpAffine(
        img,
        matrix,
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT_101,
    )

    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillConvexPoly(mask, dst_tri_cropped.astype(np.int32), 255)
    cv2.copyTo(warped_cropped, mask, canvas[y : y + h, x : x + w])


def generate_donut_render(
    image_source: np.ndarray,
    big_shape: ShapeDict,
    small_shape: ShapeDict,
    width: int,
    height: int,
    mesh_samples: int = MESH_SAMPLES,
) -> np.ndarray:
    """Déforme l'image source dans la zone annulaire entre small_shape et big_shape."""
    h_img, w_img = image_source.shape[:2]
    canvas = np.zeros((height, width, 3), dtype=np.uint8)

    # Effet miroir horizontal pour compenser la réflexion sur le miroir hémisphérique
    mirrored = cv2.flip(image_source, 1)

    outer_loop = sample_shape(big_shape, mesh_samples, strict=True)
    inner_loop = sample_shape(small_shape, mesh_samples, strict=True)
    if len(outer_loop) != len(inner_loop):
        sample_count = max(len(outer_loop), len(inner_loop))
        outer_loop = resample_closed_loop(outer_loop, sample_count)
        inner_loop = resample_closed_loop(inner_loop, sample_count)

    segment_count = len(outer_loop)
    for j in range(segment_count):
        next_j = (j + 1) % segment_count

        src_x0 = int(j * w_img / segment_count)
        src_x1 = w_img if next_j == 0 else int(next_j * w_img / segment_count)

        src_p0 = (src_x0, 0)
        src_p1 = (src_x1, 0)
        src_p2 = (src_x1, h_img)
        src_p3 = (src_x0, h_img)

        dst_p0 = outer_loop[j]
        dst_p1 = outer_loop[next_j]
        dst_p2 = inner_loop[next_j]
        dst_p3 = inner_loop[j]

        warp_triangle(mirrored, (src_p0, src_p1, src_p2), (dst_p0, dst_p1, dst_p2), canvas)
        warp_triangle(mirrored, (src_p0, src_p2, src_p3), (dst_p0, dst_p2, dst_p3), canvas)

    return canvas


class DonutRenderer:
    """Gère le rendu de la surface Pygame avec mise en cache pour les images fixes."""

    def __init__(self, width: int, height: int) -> None:
        self.width = width
        self.height = height
        self._cached_surface: pygame.Surface | None = None
        self._dirty: bool = True

    def invalidate(self) -> None:
        """Force le recalcul du rendu à la prochaine frame."""
        self._dirty = True

    def get_surface(
        self,
        image_bgr: np.ndarray,
        big_shape: ShapeDict,
        small_shape: ShapeDict,
    ) -> pygame.Surface:
        """Retourne la surface Pygame déformée (depuis le cache si rien n'a changé)."""
        if self._dirty or self._cached_surface is None:
            donut_bgr = generate_donut_render(
                image_bgr, big_shape, small_shape, self.width, self.height
            )
            donut_rgb = cv2.cvtColor(donut_bgr, cv2.COLOR_BGR2RGB)
            self._cached_surface = pygame.image.frombuffer(
                donut_rgb.tobytes(), (self.width, self.height), "RGB"
            )
            self._dirty = False
        return self._cached_surface
