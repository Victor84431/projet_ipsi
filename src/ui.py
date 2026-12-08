"""Layout et dessin de l'interface Pygame (grille H/V, boutons, panneau médias)."""

from __future__ import annotations

from dataclasses import dataclass

import pygame

from src import config
from src.geometry import GridDict, PointRef, parabola_through_three
from src.media_manager import MediaManager


@dataclass(frozen=True)
class UILayout:
    """Zones cliquables calculées dynamiquement à partir de la résolution d'écran."""

    width: int
    height: int
    point_radius: int
    btn_save: pygame.Rect
    btn_apply: pygame.Rect
    btn_h_minus: pygame.Rect
    badge_h: pygame.Rect
    btn_h_plus: pygame.Rect
    btn_v_minus: pygame.Rect
    badge_v: pygame.Rect
    btn_v_plus: pygame.Rect
    btn_media: pygame.Rect
    media_panel: pygame.Rect
    media_folder_btn: pygame.Rect
    media_list: pygame.Rect
    media_row_height: int = 34

    @classmethod
    def from_screen_size(cls, width: int, height: int) -> "UILayout":
        btn_h = 40
        y = 20
        x = 20

        btn_save = pygame.Rect(x, y, 150, btn_h)
        x = btn_save.right + 10
        btn_apply = pygame.Rect(x, y, 150, btn_h)
        x = btn_apply.right + 18

        # Contrôles lignes horizontales (- H | H: N | + H)
        btn_h_minus = pygame.Rect(x, y, 42, btn_h)
        badge_h = pygame.Rect(btn_h_minus.right + 2, y, 68, btn_h)
        btn_h_plus = pygame.Rect(badge_h.right + 2, y, 42, btn_h)
        x = btn_h_plus.right + 14

        # Contrôles lignes verticales (- V | V: N | + V)
        btn_v_minus = pygame.Rect(x, y, 42, btn_h)
        badge_v = pygame.Rect(btn_v_minus.right + 2, y, 68, btn_h)
        btn_v_plus = pygame.Rect(badge_v.right + 2, y, 42, btn_h)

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
            point_radius=max(6, int(min(width, height) * 0.009)),
            btn_save=btn_save,
            btn_apply=btn_apply,
            btn_h_minus=btn_h_minus,
            badge_h=badge_h,
            btn_h_plus=btn_h_plus,
            btn_v_minus=btn_v_minus,
            badge_v=badge_v,
            btn_v_plus=btn_v_plus,
            btn_media=pygame.Rect(width - 130, y, 110, btn_h),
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
    grid: GridDict,
    selected_ref: PointRef | None = None,
) -> None:
    """Dessine les lignes brisées H (anneaux), V (rayons), paraboles et poignées."""
    radius = layout.point_radius
    ctrl_radius = max(4, int(radius * 0.78))
    rows = grid["rows"]
    cols = grid["cols"]
    vertices = grid["vertices"]
    h_controls = grid["h_controls"]
    v_controls = grid["v_controls"]

    # 1. Polylignes droites de référence (H et V)
    for r in range(rows):
        pts = [(int(p[0]), int(p[1])) for p in vertices[r]]
        pygame.draw.lines(screen, config.COLOR_H_OUTLINE, True, pts, 1)

    for c in range(cols):
        pts = [(int(vertices[r][c][0]), int(vertices[r][c][1])) for r in range(rows)]
        pygame.draw.lines(screen, config.COLOR_V_OUTLINE, False, pts, 1)

    # 2. Courbes paraboliques verticales (vertes) + points de contrôle verticaux (cyan)
    for r in range(rows - 1):
        for c in range(cols):
            ctrl = v_controls[r][c]
            curve = parabola_through_three(
                vertices[r][c],
                ctrl,
                vertices[r + 1][c],
                samples=config.CURVE_PREVIEW_SAMPLES,
                strict=True,
            )
            if curve:
                pygame.draw.lines(
                    screen,
                    config.COLOR_V_CURVE,
                    False,
                    [(int(x), int(y)) for x, y in curve],
                    2,
                )
            center = (int(ctrl[0]), int(ctrl[1]))
            pygame.draw.circle(screen, config.COLOR_V_CONTROL_PT, center, ctrl_radius)
            if selected_ref == ("v_control", r, c):
                pygame.draw.circle(screen, config.COLOR_SELECTED_RING, center, ctrl_radius + 3, 2)

    # 3. Courbes paraboliques horizontales (rouges) + points de contrôle horizontaux (bleus)
    for r in range(rows):
        for c in range(cols):
            ctrl = h_controls[r][c]
            curve = parabola_through_three(
                vertices[r][c],
                ctrl,
                vertices[r][(c + 1) % cols],
                samples=config.CURVE_PREVIEW_SAMPLES,
                strict=True,
            )
            if curve:
                pygame.draw.lines(
                    screen,
                    config.COLOR_H_CURVE,
                    False,
                    [(int(x), int(y)) for x, y in curve],
                    2,
                )
            center = (int(ctrl[0]), int(ctrl[1]))
            pygame.draw.circle(screen, config.COLOR_H_CONTROL_PT, center, ctrl_radius)
            if selected_ref == ("h_control", r, c):
                pygame.draw.circle(screen, config.COLOR_SELECTED_RING, center, ctrl_radius + 3, 2)

    # 4. Sommets (jaunes, cerclés d'orange si ligne ajoutée, cerclés de blanc si sélectionnés)
    v_radius = max(5, radius)
    for r in range(rows):
        for c in range(cols):
            center = (int(vertices[r][c][0]), int(vertices[r][c][1]))
            pygame.draw.circle(screen, config.COLOR_VERTEX_PT, center, v_radius)
            is_manual = grid["row_manual"][r] or (c > 0 and grid["col_manual"][c])
            if is_manual:
                pygame.draw.circle(
                    screen, config.COLOR_MANUAL_VERTEX_RING, center, v_radius + 2, 2
                )
            if selected_ref == ("vertex", r, c):
                pygame.draw.circle(screen, config.COLOR_SELECTED_RING, center, v_radius + 5, 2)

    hint = font.render(
        "Glisser ou flèches (Shift: 10px) | Clic droit bleu: +V, cyan: +H, orange: supprimer | "
        "H/V (+Shift: -) | Espace: image | S: sauver",
        True,
        config.COLOR_HINT_TEXT,
    )
    screen.blit(hint, (20, layout.height - 36))


def draw_toolbar(
    screen: pygame.Surface,
    font: pygame.font.Font,
    layout: UILayout,
    show_image: bool,
    rows: int,
    cols: int,
) -> None:
    """Dessine les boutons principaux (Save, Apply/Hide, H +/-, V +/-, SOURCE)."""
    _draw_button(screen, font, layout.btn_save, "Save matrix")
    _draw_button(
        screen,
        font,
        layout.btn_apply,
        "Hide Image" if show_image else "Apply Image",
    )

    if not show_image:
        _draw_button(
            screen,
            font,
            layout.btn_h_minus,
            "-H",
            enabled=rows > config.MIN_HORIZONTAL_LINES,
        )
        _draw_badge(screen, font, layout.badge_h, f"H: {rows}")
        _draw_button(screen, font, layout.btn_h_plus, "+H")

        _draw_button(
            screen,
            font,
            layout.btn_v_minus,
            "-V",
            enabled=cols > config.MIN_VERTICAL_LINES,
        )
        _draw_badge(screen, font, layout.badge_v, f"V: {cols}")
        _draw_button(screen, font, layout.btn_v_plus, "+V")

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
    *,
    enabled: bool = True,
) -> None:
    bg = config.COLOR_BTN_BG if enabled else config.COLOR_BTN_DISABLED_BG
    fg = config.COLOR_BTN_TEXT if enabled else config.COLOR_BTN_DISABLED_TEXT
    pygame.draw.rect(screen, bg, rect)
    text_surf = font.render(label, True, fg)
    screen.blit(
        text_surf,
        (
            rect.centerx - text_surf.get_width() // 2,
            rect.centery - text_surf.get_height() // 2,
        ),
    )


def _draw_badge(
    screen: pygame.Surface,
    font: pygame.font.Font,
    rect: pygame.Rect,
    label: str,
) -> None:
    pygame.draw.rect(screen, config.COLOR_BADGE_BG, rect)
    pygame.draw.rect(screen, config.COLOR_BADGE_BORDER, rect, 1)
    text_surf = font.render(label, True, config.COLOR_BTN_TEXT)
    screen.blit(
        text_surf,
        (
            rect.centerx - text_surf.get_width() // 2,
            rect.centery - text_surf.get_height() // 2,
        ),
    )
