"""Layout et dessin de l'interface Pygame (grille H/V, boutons, panneaux médias/calibrations)."""

from __future__ import annotations

from dataclasses import dataclass

import pygame

from src import config
from src.geometry import (
    GridDict,
    PointRef,
    get_h_control_pos,
    get_v_control_pos,
    parabola_through_three,
)
from src.media_manager import MediaManager
from src.storage import CalibrationManager, format_calibration_label


@dataclass(frozen=True)
class UILayout:
    """Zones cliquables calculées dynamiquement à partir de la résolution d'écran."""

    width: int
    height: int
    point_radius: int
    btn_save: pygame.Rect
    btn_apply: pygame.Rect
    btn_reset: pygame.Rect
    btn_set_default: pygame.Rect
    btn_h_minus: pygame.Rect
    badge_h: pygame.Rect
    btn_h_plus: pygame.Rect
    btn_v_minus: pygame.Rect
    badge_v: pygame.Rect
    btn_v_plus: pygame.Rect
    btn_calib: pygame.Rect
    btn_media: pygame.Rect
    side_panel: pygame.Rect
    media_folder_btn: pygame.Rect
    media_list: pygame.Rect
    calib_save_btn: pygame.Rect
    calib_set_default_btn: pygame.Rect
    calib_reset_default_btn: pygame.Rect
    calib_factory_reset_btn: pygame.Rect
    calib_list: pygame.Rect
    list_row_height: int = 34

    @classmethod
    def from_screen_size(cls, width: int, height: int) -> "UILayout":
        btn_h = 38
        y = 18
        x = 16

        btn_save = pygame.Rect(x, y, 112, btn_h)
        x = btn_save.right + 8
        btn_apply = pygame.Rect(x, y, 122, btn_h)
        x = btn_apply.right + 8
        btn_reset = pygame.Rect(x, y, 86, btn_h)
        x = btn_reset.right + 8
        btn_set_default = pygame.Rect(x, y, 134, btn_h)
        x = btn_set_default.right + 14

        # Contrôles lignes horizontales (-H | H: N | +H)
        btn_h_minus = pygame.Rect(x, y, 38, btn_h)
        badge_h = pygame.Rect(btn_h_minus.right + 2, y, 58, btn_h)
        btn_h_plus = pygame.Rect(badge_h.right + 2, y, 38, btn_h)
        x = btn_h_plus.right + 10

        # Contrôles lignes verticales (-V | V: N | +V)
        btn_v_minus = pygame.Rect(x, y, 38, btn_h)
        badge_v = pygame.Rect(btn_v_minus.right + 2, y, 58, btn_h)
        btn_v_plus = pygame.Rect(badge_v.right + 2, y, 38, btn_h)

        # Boutons de panneaux à droite (CALIB | SOURCE)
        btn_media = pygame.Rect(width - 116, y, 100, btn_h)
        btn_calib = pygame.Rect(btn_media.x - 108, y, 100, btn_h)

        # Panneau latéral partagé (médias ou calibrations)
        panel = pygame.Rect(width - 380, 68, 364, height - 88)
        folder_btn = pygame.Rect(panel.x + 14, panel.y + 42, panel.width - 28, 36)
        media_list = pygame.Rect(
            panel.x + 12,
            folder_btn.bottom + 10,
            panel.width - 24,
            max(0, panel.height - 150),
        )

        # Boutons internes du panneau Calibrations (2 rangées de 2 boutons)
        half_w = (panel.width - 28 - 8) // 2
        row1_y = panel.y + 42
        row2_y = row1_y + 40
        calib_save_btn = pygame.Rect(panel.x + 14, row2_y, half_w, 34)
        calib_set_default_btn = pygame.Rect(calib_save_btn.right + 8, row1_y, half_w, 34)
        calib_reset_default_btn = pygame.Rect(panel.x + 14, row2_y, half_w, 34)
        calib_factory_reset_btn = pygame.Rect(calib_reset_default_btn.right + 8, row2_y, half_w, 34)
        calib_list = pygame.Rect(
            panel.x + 12,
            row2_y + 44,
            panel.width - 24,
            max(0, panel.height - 196),
        )

        return cls(
            width=width,
            height=height,
            point_radius=max(6, int(min(width, height) * 0.009)),
            btn_save=btn_save,
            btn_apply=btn_apply,
            btn_reset=btn_reset,
            btn_set_default=btn_set_default,
            btn_h_minus=btn_h_minus,
            badge_h=badge_h,
            btn_h_plus=btn_h_plus,
            btn_v_minus=btn_v_minus,
            badge_v=badge_v,
            btn_v_plus=btn_v_plus,
            btn_calib=btn_calib,
            btn_media=btn_media,
            side_panel=panel,
            media_folder_btn=folder_btn,
            media_list=media_list,
            calib_save_btn=calib_save_btn,
            calib_set_default_btn=calib_set_default_btn,
            calib_reset_default_btn=calib_reset_default_btn,
            calib_factory_reset_btn=calib_factory_reset_btn,
            calib_list=calib_list,
        )

    @property
    def visible_media_rows(self) -> int:
        return max(1, self.media_list.height // self.list_row_height)

    @property
    def visible_calib_rows(self) -> int:
        return max(1, self.calib_list.height // self.list_row_height)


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

    # 2. Courbes paraboliques verticales (vertes) + points de contrôle verticaux (cyan) sur la courbe
    for r in range(rows - 1):
        for c in range(cols):
            apex = v_controls[r][c]
            curve = parabola_through_three(
                vertices[r][c],
                apex,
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
            handle = get_v_control_pos(grid, r, c)
            center = (int(handle[0]), int(handle[1]))
            pygame.draw.circle(screen, config.COLOR_V_CONTROL_PT, center, ctrl_radius)
            if selected_ref == ("v_control", r, c):
                pygame.draw.circle(screen, config.COLOR_SELECTED_RING, center, ctrl_radius + 3, 2)

    # 3. Courbes paraboliques horizontales (rouges) + points de contrôle horizontaux (bleus) sur la courbe
    for r in range(rows):
        for c in range(cols):
            apex = h_controls[r][c]
            curve = parabola_through_three(
                vertices[r][c],
                apex,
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
            handle = get_h_control_pos(grid, r, c)
            center = (int(handle[0]), int(handle[1]))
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
        "Glisser (Shift: sans courber) | Clic droit bleu: +V, cyan: +H, orange: - | "
        "S: sauver (date/h) | R: reset (Shift: usine) | Espace: image",
        True,
        config.COLOR_HINT_TEXT,
    )
    screen.blit(hint, (16, layout.height - 34))


def draw_toolbar(
    screen: pygame.Surface,
    font: pygame.font.Font,
    layout: UILayout,
    show_image: bool,
    rows: int,
    cols: int,
    *,
    calib_menu_open: bool = False,
    media_menu_open: bool = False,
) -> None:
    """Dessine la barre d'outils principale."""
    _draw_button(screen, font, layout.btn_save, "Save calib")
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
            layout.btn_reset,
            "Reset",
            bg_color=config.COLOR_BTN_WARN_BG,
        )
        _draw_button(
            screen,
            font,
            layout.btn_set_default,
            "Set as default",
            bg_color=config.COLOR_BTN_ACCENT_BG,
        )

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

    _draw_toggle_button(screen, font, layout.btn_calib, "CALIB", active=calib_menu_open)
    _draw_toggle_button(screen, font, layout.btn_media, "SOURCE", active=media_menu_open)


def draw_media_panel(
    screen: pygame.Surface,
    font: pygame.font.Font,
    layout: UILayout,
    media_manager: MediaManager,
    scroll_offset: int,
) -> None:
    """Dessine le panneau latéral de sélection du dossier et des médias."""
    panel = layout.side_panel
    _draw_panel_frame(screen, font, panel, "Bibliothèque de médias")

    pygame.draw.rect(screen, config.COLOR_FOLDER_BTN_BG, layout.media_folder_btn)
    folder_label = media_manager.folder.name or str(media_manager.folder)
    folder_text = font.render(f"Dossier : {folder_label}", True, (240, 240, 240))
    screen.set_clip(layout.media_folder_btn)
    screen.blit(
        folder_text,
        (layout.media_folder_btn.x + 10, layout.media_folder_btn.y + 9),
    )
    screen.set_clip(None)

    labels = [path.name for path in media_manager.files]
    _draw_scrollable_list(
        screen,
        font,
        layout.media_list,
        labels,
        media_manager.selected_index,
        scroll_offset,
        layout.list_row_height,
        empty_message="Aucun média dans ce dossier",
    )
    _draw_panel_footer(screen, font, panel, media_manager.status)


def draw_calibration_panel(
    screen: pygame.Surface,
    font: pygame.font.Font,
    layout: UILayout,
    calib_manager: CalibrationManager,
    scroll_offset: int,
) -> None:
    """Dessine le panneau latéral de gestion des calibrations (sauvegarde, chargement, défaut)."""
    panel = layout.side_panel
    _draw_panel_frame(screen, font, panel, "Calibrations sauvegardées")

    _draw_button(screen, font, layout.calib_save_btn, "+ Sauvegarder")
    _draw_button(
        screen,
        font,
        layout.calib_set_default_btn,
        "Set as default",
        bg_color=config.COLOR_BTN_ACCENT_BG,
    )
    _draw_button(
        screen,
        font,
        layout.calib_reset_default_btn,
        "Reset défaut",
        bg_color=config.COLOR_BTN_WARN_BG,
    )
    _draw_button(screen, font, layout.calib_factory_reset_btn, "Reset usine")

    labels = [format_calibration_label(path) for path in calib_manager.files]
    _draw_scrollable_list(
        screen,
        font,
        layout.calib_list,
        labels,
        calib_manager.selected_index,
        scroll_offset,
        layout.list_row_height,
        empty_message="Aucune calibration sauvegardée",
    )

    default_info = "Défaut : enregistré" if calib_manager.has_default() else "Défaut : grille 2x4"
    _draw_panel_footer(screen, font, panel, calib_manager.status, subtitle=default_info)


def draw_toast(
    screen: pygame.Surface,
    font: pygame.font.Font,
    layout: UILayout,
    message: str,
) -> None:
    """Affiche une notification temporaire en bas au centre de l'écran."""
    if not message:
        return
    text_surf = font.render(message, True, config.COLOR_TOAST_TEXT)
    pad_x, pad_y = 18, 8
    rect = pygame.Rect(
        0,
        0,
        text_surf.get_width() + pad_x * 2,
        text_surf.get_height() + pad_y * 2,
    )
    rect.centerx = layout.width // 2
    rect.bottom = layout.height - 54

    toast_surf = pygame.Surface(rect.size, pygame.SRCALPHA)
    toast_surf.fill(config.COLOR_TOAST_BG)
    screen.blit(toast_surf, rect.topleft)
    pygame.draw.rect(screen, config.COLOR_TOAST_BORDER, rect, 1)
    screen.blit(text_surf, (rect.x + pad_x, rect.y + pad_y))


def _draw_panel_frame(
    screen: pygame.Surface,
    font: pygame.font.Font,
    panel: pygame.Rect,
    title_str: str,
) -> None:
    panel_surface = pygame.Surface(panel.size, pygame.SRCALPHA)
    panel_surface.fill(config.COLOR_PANEL_BG)
    screen.blit(panel_surface, panel.topleft)
    pygame.draw.rect(screen, config.COLOR_PANEL_BORDER, panel, 1)

    title = font.render(title_str, True, config.COLOR_PANEL_TITLE)
    screen.blit(title, (panel.x + 14, panel.y + 12))


def _draw_scrollable_list(
    screen: pygame.Surface,
    font: pygame.font.Font,
    list_rect: pygame.Rect,
    labels: list[str],
    selected_index: int,
    scroll_offset: int,
    row_height: int,
    *,
    empty_message: str,
) -> None:
    pygame.draw.rect(screen, config.COLOR_LIST_BG, list_rect)
    visible_rows = max(1, list_rect.height // row_height)

    screen.set_clip(list_rect)
    if not labels:
        empty_txt = font.render(empty_message, True, config.COLOR_STATUS_TEXT)
        screen.blit(empty_txt, (list_rect.x + 10, list_rect.y + 12))
        screen.set_clip(None)
        return

    end_idx = min(scroll_offset + visible_rows, len(labels))
    for row, idx in enumerate(range(scroll_offset, end_idx)):
        row_rect = pygame.Rect(
            list_rect.x,
            list_rect.y + row * row_height,
            list_rect.width,
            row_height,
        )
        if idx == selected_index:
            pygame.draw.rect(screen, config.COLOR_LIST_ROW_SELECTED, row_rect)
        elif row % 2 == 1:
            pygame.draw.rect(screen, config.COLOR_LIST_ROW_ALT, row_rect)

        label = font.render(labels[idx], True, config.COLOR_LIST_TEXT)
        screen.blit(label, (row_rect.x + 10, row_rect.y + 8))
    screen.set_clip(None)


def _draw_panel_footer(
    screen: pygame.Surface,
    font: pygame.font.Font,
    panel: pygame.Rect,
    status: str,
    *,
    subtitle: str = "",
) -> None:
    status_area = pygame.Rect(panel.x + 12, panel.bottom - 56, panel.width - 24, 46)
    screen.set_clip(status_area)
    line1 = font.render(status, True, config.COLOR_STATUS_TEXT)
    screen.blit(line1, (status_area.x, status_area.y + 2))
    if subtitle:
        line2 = font.render(subtitle, True, config.COLOR_HINT_TEXT)
        screen.blit(line2, (status_area.x, status_area.y + 24))
    screen.set_clip(None)


def _draw_toggle_button(
    screen: pygame.Surface,
    font: pygame.font.Font,
    rect: pygame.Rect,
    label: str,
    *,
    active: bool,
) -> None:
    btn_surf = pygame.Surface(rect.size, pygame.SRCALPHA)
    bg = config.COLOR_MEDIA_BTN_ACTIVE_BG if active else config.COLOR_MEDIA_BTN_BG
    pygame.draw.rect(btn_surf, bg, btn_surf.get_rect())
    screen.blit(btn_surf, rect.topleft)
    pygame.draw.rect(screen, config.COLOR_MEDIA_BTN_BORDER, rect, 1)

    text_surf = font.render(label, True, config.COLOR_BTN_TEXT)
    screen.blit(
        text_surf,
        (
            rect.centerx - text_surf.get_width() // 2,
            rect.centery - text_surf.get_height() // 2,
        ),
    )


def _draw_button(
    screen: pygame.Surface,
    font: pygame.font.Font,
    rect: pygame.Rect,
    label: str,
    *,
    enabled: bool = True,
    bg_color: tuple[int, int, int] | None = None,
) -> None:
    if enabled:
        bg = bg_color if bg_color is not None else config.COLOR_BTN_BG
        fg = config.COLOR_BTN_TEXT
    else:
        bg = config.COLOR_BTN_DISABLED_BG
        fg = config.COLOR_BTN_DISABLED_TEXT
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
