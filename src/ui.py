"""Layout et dessin de l'interface Pygame (overlay de calibration, boutons, panneau médias)."""

from __future__ import annotations

from dataclasses import dataclass

import pygame

from src import config
from src.geometry import ShapeDict, parabola_through_three
from src.media_manager import MediaManager


@dataclass(frozen=True)
class UILayout:
    """Zones cliquables calculées dynamiquement à partir de la résolution d'écran."""

    width: int
    height: int
    point_radius: int
    btn_save: pygame.Rect
    btn_apply: pygame.Rect
    btn_media: pygame.Rect
    media_panel: pygame.Rect
    media_folder_btn: pygame.Rect
    media_list: pygame.Rect
    media_row_height: int = 34

    @classmethod
    def from_screen_size(cls, width: int, height: int) -> "UILayout":
        btn_w, btn_h = 180, 40
        panel = pygame.Rect(width - 380, 72, 360, height - 92)
        folder_btn = pygame.Rect(panel.x + 14, panel.y + 42, panel.width - 28, 38)
        media_list = pygame.Rect(
            panel.x + 12,
            folder_btn.bottom + 10,
            panel.width - 24,
            max(0, panel.height - 132),
        )
        return cls(
            width=width,
            height=height,
            point_radius=max(6, int(min(width, height) * 0.01)),
            btn_save=pygame.Rect(20, 20, btn_w, btn_h),
            btn_apply=pygame.Rect(20 + btn_w + 10, 20, btn_w, btn_h),
            btn_media=pygame.Rect(width - 130, 20, 110, 40),
            media_panel=panel,
            media_folder_btn=folder_btn,
            media_list=media_list,
        )

    @property
    def visible_media_rows(self) -> int:
        return max(1, self.media_list.height // self.media_row_height)


def draw_calibration_overlay(
    screen: pygame.Surface,
    font: pygame.font.Font,
    layout: UILayout,
    big_shape: ShapeDict,
    small_shape: ShapeDict,
) -> None:
    """Dessine les polygones, courbes paraboliques et poignées de calibration."""
    radius = layout.point_radius
    shapes_with_colors = (
        (big_shape, config.COLOR_BIG_OUTLINE),
        (small_shape, config.COLOR_SMALL_OUTLINE),
    )

    for shape, outline_color in shapes_with_colors:
        vertices = shape["vertices"]
        pygame.draw.lines(screen, outline_color, True, vertices, 2)

        for i, control in enumerate(shape["controls"]):
            pygame.draw.circle(
                screen,
                config.COLOR_CONTROL_PT,
                (int(control[0]), int(control[1])),
                max(4, int(radius // 1.2)),
            )
            curve = parabola_through_three(
                vertices[i],
                control,
                vertices[(i + 1) % len(vertices)],
                samples=config.CURVE_PREVIEW_SAMPLES,
                strict=False,
            )
            if curve:
                pygame.draw.lines(
                    screen,
                    config.COLOR_CURVE,
                    False,
                    [(int(x), int(y)) for x, y in curve],
                    2,
                )

        for i, vertex in enumerate(vertices):
            center = (int(vertex[0]), int(vertex[1]))
            pygame.draw.circle(screen, config.COLOR_VERTEX_PT, center, max(5, radius))
            if shape["manual_vertices"][i]:
                pygame.draw.circle(
                    screen, config.COLOR_MANUAL_VERTEX_RING, center, max(5, radius) + 2, 2
                )

    hint = font.render(
        "Click point, then arrows to move (Shift: 10px). "
        "Right-click blue: split; orange-ringed yellow: merge. S: save.",
        True,
        config.COLOR_HINT_TEXT,
    )
    screen.blit(hint, (20, layout.height - 40))


def draw_toolbar(
    screen: pygame.Surface,
    font: pygame.font.Font,
    layout: UILayout,
    show_image: bool,
) -> None:
    """Dessine les boutons principaux (Save, Apply/Hide, SOURCE)."""
    _draw_button(screen, font, layout.btn_save, "Save matrix")
    _draw_button(
        screen,
        font,
        layout.btn_apply,
        "Hide Image" if show_image else "Apply Image",
    )

    media_btn_surf = pygame.Surface(layout.btn_media.size, pygame.SRCALPHA)
    pygame.draw.rect(media_btn_surf, config.COLOR_MEDIA_BTN_BG, media_btn_surf.get_rect())
    screen.blit(media_btn_surf, layout.btn_media.topleft)
    pygame.draw.rect(screen, config.COLOR_MEDIA_BTN_BORDER, layout.btn_media, 1)

    txt_media = font.render("SOURCE", True, config.COLOR_BTN_TEXT)
    screen.blit(
        txt_media,
        (
            layout.btn_media.centerx - txt_media.get_width() // 2,
            layout.btn_media.centery - txt_media.get_height() // 2,
        ),
    )


def draw_media_panel(
    screen: pygame.Surface,
    font: pygame.font.Font,
    layout: UILayout,
    media_manager: MediaManager,
    scroll_offset: int,
) -> None:
    """Dessine le panneau latéral de sélection du dossier et des médias."""
    panel = layout.media_panel
    panel_surface = pygame.Surface(panel.size, pygame.SRCALPHA)
    panel_surface.fill(config.COLOR_PANEL_BG)
    screen.blit(panel_surface, panel.topleft)
    pygame.draw.rect(screen, config.COLOR_PANEL_BORDER, panel, 1)

    title = font.render("Bibliothèque de médias", True, config.COLOR_PANEL_TITLE)
    screen.blit(title, (panel.x + 14, panel.y + 12))

    pygame.draw.rect(screen, config.COLOR_FOLDER_BTN_BG, layout.media_folder_btn)
    folder_label = media_manager.folder.name or str(media_manager.folder)
    folder_text = font.render(f"Dossier : {folder_label}", True, (240, 240, 240))
    screen.set_clip(layout.media_folder_btn)
    screen.blit(
        folder_text,
        (layout.media_folder_btn.x + 10, layout.media_folder_btn.y + 10),
    )
    screen.set_clip(None)

    pygame.draw.rect(screen, config.COLOR_LIST_BG, layout.media_list)
    visible_rows = layout.visible_media_rows
    end_idx = min(scroll_offset + visible_rows, len(media_manager.files))

    screen.set_clip(layout.media_list)
    for row, media_idx in enumerate(range(scroll_offset, end_idx)):
        row_rect = pygame.Rect(
            layout.media_list.x,
            layout.media_list.y + row * layout.media_row_height,
            layout.media_list.width,
            layout.media_row_height,
        )
        if media_idx == media_manager.selected_index:
            pygame.draw.rect(screen, config.COLOR_LIST_ROW_SELECTED, row_rect)
        elif row % 2 == 1:
            pygame.draw.rect(screen, config.COLOR_LIST_ROW_ALT, row_rect)

        label = font.render(media_manager.files[media_idx].name, True, config.COLOR_LIST_TEXT)
        screen.blit(label, (row_rect.x + 8, row_rect.y + 8))
    screen.set_clip(None)

    status_area = pygame.Rect(panel.x + 12, panel.bottom - 62, panel.width - 24, 48)
    status_text = font.render(media_manager.status, True, config.COLOR_STATUS_TEXT)
    screen.set_clip(status_area)
    screen.blit(status_text, (status_area.x, status_area.y + 4))
    screen.set_clip(None)


def _draw_button(
    screen: pygame.Surface,
    font: pygame.font.Font,
    rect: pygame.Rect,
    label: str,
) -> None:
    pygame.draw.rect(screen, config.COLOR_BTN_BG, rect)
    text_surf = font.render(label, True, config.COLOR_BTN_TEXT)
    screen.blit(
        text_surf,
        (
            rect.centerx - text_surf.get_width() // 2,
            rect.centery - text_surf.get_height() // 2,
        ),
    )
