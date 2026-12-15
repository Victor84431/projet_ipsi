"""Boucle principale et gestion des interactions de l'application de projection."""

from __future__ import annotations

from pathlib import Path

import pygame

from src import config
from src.geometry import (
    GridDict,
    PointRef,
    create_default_grid,
    drag_grid_point,
    find_grid_point_hit,
    get_grid_point,
    insert_horizontal_line,
    insert_vertical_line,
    move_grid_point,
    remove_horizontal_line,
    remove_vertical_line,
)
from src.media_manager import MediaManager, select_folder_dialog
from src.renderer import DonutRenderer
from src.storage import CalibrationManager, format_calibration_label
from src.ui import (
    UILayout,
    draw_calibration_overlay,
    draw_calibration_panel,
    draw_media_panel,
    draw_toast,
    draw_toolbar,
)


class ProjectionApp:
    """Orchestre la calibration interactive (grille H/V) et la projection temps réel."""

    def __init__(
        self,
        *,
        sources_dir: Path = config.SOURCES_DIR,
        calibration_path: Path = config.DEFAULT_CALIBRATION_PATH,
        calibrations_dir: Path | None = None,
        initial_media: Path | None = None,
        force_1080: bool = False,
        windowed: bool = False,
    ) -> None:
        self.calibration_path = calibration_path
        self.initial_media = initial_media
        self.force_1080 = force_1080
        self.windowed = windowed

        pygame.init()
        self.screen = self._init_display()
        self.screen_width, self.screen_height = self.screen.get_size()
        pygame.display.set_caption(config.WINDOW_TITLE)

        self.clock = pygame.time.Clock()
        self.font = pygame.font.SysFont(None, 22)
        self.layout = UILayout.from_screen_size(self.screen_width, self.screen_height)
        self.renderer = DonutRenderer(self.screen_width, self.screen_height)

        self.calib_manager = CalibrationManager(
            default_path=calibration_path,
            calibrations_dir=calibrations_dir,
        )
        self.grid: GridDict = self._init_grid()

        self.media_manager = MediaManager(sources_dir)
        self.media_manager.load_initial_media(
            preferred_path=initial_media,
            now_ms=pygame.time.get_ticks(),
        )

        self.show_image: bool = False
        self.media_menu_open: bool = False
        self.calib_menu_open: bool = False
        self.media_scroll: int = 0
        self.calib_scroll: int = 0

        self.toast_message: str = ""
        self.toast_until_ms: int = 0

        self.selected_point: PointRef | None = None
        self.last_touched: PointRef | None = None
        self.dragging: bool = False
        self.running: bool = True

    def _init_display(self) -> pygame.Surface:
        info = pygame.display.Info()
        if self.force_1080:
            size = config.FORCE_1080_SIZE
        elif self.windowed:
            size = config.DEFAULT_WINDOWED_SIZE
        else:
            size = (info.current_w, info.current_h)

        flags = 0 if self.windowed else pygame.FULLSCREEN
        return pygame.display.set_mode(size, flags)

    def _init_grid(self) -> GridDict:
        loaded = self.calib_manager.load_default()
        if loaded is not None:
            return loaded
        return create_default_grid(self.screen_width, self.screen_height)

    def _notify(self, message: str) -> None:
        self.toast_message = message
        self.toast_until_ms = pygame.time.get_ticks() + config.TOAST_DURATION_MS

    def _apply_new_grid(self, new_grid: GridDict) -> None:
        self.grid = new_grid
        self.selected_point = None
        self.last_touched = None
        self.dragging = False
        self.renderer.invalidate_geometry()

    def save_grid(self) -> None:
        """Sauvegarde la calibration courante dans un fichier nommé par date et heure."""
        saved = self.calib_manager.save_timestamped(self.grid)
        if saved is not None:
            self.calib_scroll = 0
            self._notify(f"Calibration sauvegardée : {format_calibration_label(saved)}")
        else:
            self._notify("Échec de la sauvegarde de la calibration")

    def set_as_default(self) -> None:
        """Enregistre la calibration courante comme calibration par défaut."""
        if self.calib_manager.save_as_default(self.grid):
            self._notify("Calibration définie par défaut")
        else:
            self._notify("Échec : impossible de définir par défaut")

    def reset_calibration(self, *, factory: bool = False) -> None:
        """Réinitialise la calibration au défaut enregistré (ou grille 2x4 si factory/absent)."""
        if not factory:
            loaded = self.calib_manager.load_default()
            if loaded is not None:
                self._apply_new_grid(loaded)
                self._notify("Calibration réinitialisée (défaut enregistré)")
                return

        self._apply_new_grid(create_default_grid(self.screen_width, self.screen_height))
        self.calib_manager.current_path = None
        self.calib_manager.selected_index = -1
        self.calib_manager.status = "Grille réinitialisée (2x4)"
        self._notify("Calibration réinitialisée (grille par défaut 2x4)")

    def _add_horizontal_line(self, after_row: int | None = None) -> None:
        new_row = insert_horizontal_line(self.grid, after_row=after_row)
        self.last_touched = ("vertex", new_row, 0)
        self.selected_point = None
        self.dragging = False
        self.renderer.invalidate_geometry()

    def _remove_horizontal_line(self, row: int | None = None) -> None:
        if row is None and self.last_touched is not None:
            kind, touched_row, _ = self.last_touched
            if kind in ("vertex", "h_control") and 0 < touched_row < self.grid["rows"] - 1:
                row = touched_row
        if remove_horizontal_line(self.grid, row=row):
            self.last_touched = None
            self.selected_point = None
            self.dragging = False
            self.renderer.invalidate_geometry()

    def _add_vertical_line(self, after_col: int | None = None) -> None:
        new_col = insert_vertical_line(self.grid, after_col=after_col)
        self.last_touched = ("vertex", 0, new_col)
        self.selected_point = None
        self.dragging = False
        self.renderer.invalidate_geometry()

    def _remove_vertical_line(self, col: int | None = None) -> None:
        if col is None and self.last_touched is not None:
            kind, _, touched_col = self.last_touched
            if kind in ("vertex", "v_control") and 0 < touched_col < self.grid["cols"]:
                col = touched_col
        if remove_vertical_line(self.grid, col=col):
            self.last_touched = None
            self.selected_point = None
            self.dragging = False
            self.renderer.invalidate_geometry()

    def run(self) -> None:
        """Lance la boucle principale Pygame jusqu'à fermeture."""
        try:
            while self.running:
                self._handle_events()
                self._update()
                self._render()
                self.clock.tick(config.TARGET_FPS)
        finally:
            self.media_manager.release()
            pygame.quit()

    def _handle_events(self) -> None:
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT:
                self.running = False
            elif ev.type == pygame.KEYDOWN:
                self._handle_keydown(ev)
            elif ev.type == pygame.MOUSEBUTTONDOWN:
                self._handle_mouse_down(ev)
            elif ev.type == pygame.MOUSEMOTION:
                self._handle_mouse_motion(ev)
            elif ev.type == pygame.MOUSEWHEEL:
                self._handle_mouse_wheel(ev)
            elif ev.type == pygame.MOUSEBUTTONUP:
                self.dragging = False
                self.selected_point = None

    def _handle_keydown(self, ev: pygame.event.Event) -> None:
        if ev.key == pygame.K_ESCAPE:
            if self.media_menu_open or self.calib_menu_open:
                self.media_menu_open = False
                self.calib_menu_open = False
            else:
                self.running = False
            return

        if self.media_menu_open:
            if ev.key in (pygame.K_UP, pygame.K_DOWN):
                self._navigate_media_list(step=1 if ev.key == pygame.K_DOWN else -1)
                return
            if ev.key in (pygame.K_RETURN, pygame.K_KP_ENTER):
                idx = self.media_manager.selected_index
                if self.media_manager.load_index(idx, now_ms=pygame.time.get_ticks()):
                    self.show_image = True
                    self.renderer.invalidate_frame()
                return

        if self.calib_menu_open:
            if ev.key in (pygame.K_UP, pygame.K_DOWN):
                self._navigate_calib_list(step=1 if ev.key == pygame.K_DOWN else -1)
                return
            if ev.key in (pygame.K_RETURN, pygame.K_KP_ENTER):
                idx = self.calib_manager.selected_index
                loaded = self.calib_manager.load_index(idx)
                if loaded is not None:
                    self._apply_new_grid(loaded)
                    self._notify(self.calib_manager.status)
                return

        shift = bool(ev.mod & pygame.KMOD_SHIFT)

        if ev.key == pygame.K_s:
            if shift:
                self.set_as_default()
            else:
                self.save_grid()
            return

        if ev.key == pygame.K_SPACE and not self.media_menu_open and not self.calib_menu_open:
            if self.media_manager.current_frame is not None:
                self.show_image = not self.show_image
            return

        if not self.show_image and not self.media_menu_open and not self.calib_menu_open:
            if ev.key == pygame.K_r:
                self.reset_calibration(factory=shift)
                return

            if ev.key == pygame.K_h:
                if shift:
                    self._remove_horizontal_line()
                else:
                    self._add_horizontal_line()
                return

            if ev.key == pygame.K_v:
                if shift:
                    self._remove_vertical_line()
                else:
                    self._add_vertical_line()
                return

            if (
                ev.key in (pygame.K_LEFT, pygame.K_RIGHT, pygame.K_UP, pygame.K_DOWN)
                and self.last_touched is not None
                and get_grid_point(self.grid, self.last_touched) is not None
            ):
                kind, row, col = self.last_touched
                distance = 10 if shift else 1
                dx, dy = {
                    pygame.K_LEFT: (-distance, 0),
                    pygame.K_RIGHT: (distance, 0),
                    pygame.K_UP: (0, -distance),
                    pygame.K_DOWN: (0, distance),
                }[ev.key]
                if move_grid_point(self.grid, kind, row, col, dx, dy):
                    self.renderer.invalidate_geometry()

    def _navigate_media_list(self, step: int) -> None:
        files = self.media_manager.files
        if not files:
            return
        new_idx = max(0, min(self.media_manager.selected_index + step, len(files) - 1))
        self.media_manager.selected_index = new_idx

        if new_idx < self.media_scroll:
            self.media_scroll = new_idx
        visible = self.layout.visible_media_rows
        if new_idx >= self.media_scroll + visible:
            self.media_scroll = new_idx - visible + 1

    def _navigate_calib_list(self, step: int) -> None:
        files = self.calib_manager.files
        if not files:
            return
        base = self.calib_manager.selected_index
        new_idx = 0 if base < 0 else max(0, min(base + step, len(files) - 1))
        self.calib_manager.selected_index = new_idx

        if new_idx < self.calib_scroll:
            self.calib_scroll = new_idx
        visible = self.layout.visible_calib_rows
        if new_idx >= self.calib_scroll + visible:
            self.calib_scroll = new_idx - visible + 1

    def _handle_mouse_down(self, ev: pygame.event.Event) -> None:
        mx, my = ev.pos

        if ev.button == 1 and self.layout.btn_media.collidepoint((mx, my)):
            self.media_menu_open = not self.media_menu_open
            if self.media_menu_open:
                self.calib_menu_open = False
            self.selected_point = None
            self.dragging = False
            return

        if ev.button == 1 and self.layout.btn_calib.collidepoint((mx, my)):
            self.calib_menu_open = not self.calib_menu_open
            if self.calib_menu_open:
                self.media_menu_open = False
                self.calib_manager.refresh()
                max_scroll = max(
                    0, len(self.calib_manager.files) - self.layout.visible_calib_rows
                )
                self.calib_scroll = min(self.calib_scroll, max_scroll)
            self.selected_point = None
            self.dragging = False
            return

        if self.media_menu_open:
            if ev.button == 1:
                if self.layout.side_panel.collidepoint((mx, my)):
                    self._handle_media_panel_click(mx, my)
                else:
                    self.media_menu_open = False
            return

        if self.calib_menu_open:
            if ev.button == 1:
                if self.layout.side_panel.collidepoint((mx, my)):
                    self._handle_calib_panel_click(mx, my)
                else:
                    self.calib_menu_open = False
            return

        if ev.button == 1 and self.layout.btn_save.collidepoint((mx, my)):
            self.save_grid()
            return

        if ev.button == 1 and self.layout.btn_apply.collidepoint((mx, my)):
            if self.media_manager.current_frame is not None:
                self.show_image = not self.show_image
            return

        if not self.show_image:
            if ev.button == 1:
                if self.layout.btn_reset.collidepoint((mx, my)):
                    shift = bool(pygame.key.get_mods() & pygame.KMOD_SHIFT)
                    self.reset_calibration(factory=shift)
                    return
                if self.layout.btn_set_default.collidepoint((mx, my)):
                    self.set_as_default()
                    return
                if self.layout.btn_h_plus.collidepoint((mx, my)):
                    self._add_horizontal_line()
                    return
                if self.layout.btn_h_minus.collidepoint((mx, my)):
                    self._remove_horizontal_line()
                    return
                if self.layout.btn_v_plus.collidepoint((mx, my)):
                    self._add_vertical_line()
                    return
                if self.layout.btn_v_minus.collidepoint((mx, my)):
                    self._remove_vertical_line()
                    return

            self._handle_edit_click(mx, my, ev.button)

    def _handle_media_panel_click(self, mx: int, my: int) -> None:
        if self.layout.media_folder_btn.collidepoint((mx, my)):
            chosen = select_folder_dialog(self.media_manager.folder)
            if chosen is not None:
                self.media_manager.set_folder(chosen)
                self.media_scroll = 0
            return

        if self.layout.media_list.collidepoint((mx, my)):
            row = (my - self.layout.media_list.y) // self.layout.list_row_height
            media_index = self.media_scroll + row
            if self.media_manager.load_index(media_index, now_ms=pygame.time.get_ticks()):
                self.show_image = True
                self.renderer.invalidate_frame()

    def _handle_calib_panel_click(self, mx: int, my: int) -> None:
        if self.layout.calib_save_btn.collidepoint((mx, my)):
            self.save_grid()
            return

        if self.layout.calib_set_default_btn.collidepoint((mx, my)):
            self.set_as_default()
            return

        if self.layout.calib_reset_default_btn.collidepoint((mx, my)):
            self.reset_calibration(factory=False)
            return

        if self.layout.calib_factory_reset_btn.collidepoint((mx, my)):
            self.reset_calibration(factory=True)
            return

        if self.layout.calib_list.collidepoint((mx, my)):
            row = (my - self.layout.calib_list.y) // self.layout.list_row_height
            calib_index = self.calib_scroll + row
            loaded = self.calib_manager.load_index(calib_index)
            if loaded is not None:
                self._apply_new_grid(loaded)
                self._notify(self.calib_manager.status)

    def _handle_edit_click(self, mx: int, my: int, button: int) -> None:
        hit_radius = self.layout.point_radius * 2

        if button == 3:
            hit = find_grid_point_hit(self.grid, mx, my, hit_radius, right_click_mode=True)
            if hit is None:
                return
            kind, row, col = hit
            if kind == "h_control":
                # Clic droit sur un point de contrôle horizontal -> ajoute une ligne verticale
                new_col = insert_vertical_line(self.grid, after_col=col)
                self.last_touched = ("vertex", row, new_col)
                self.renderer.invalidate_geometry()
                return
            if kind == "v_control":
                # Clic droit sur un point de contrôle vertical -> ajoute une ligne horizontale
                new_row = insert_horizontal_line(self.grid, after_row=row)
                self.last_touched = ("vertex", new_row, col)
                self.renderer.invalidate_geometry()
                return
            if kind == "vertex":
                # Clic droit sur un sommet manuel -> supprime la ligne H ou V correspondante
                is_row_m = self.grid["row_manual"][row]
                is_col_m = col > 0 and self.grid["col_manual"][col]
                shift = bool(pygame.key.get_mods() & pygame.KMOD_SHIFT)
                if is_row_m and is_col_m:
                    if shift:
                        self._remove_horizontal_line(row=row)
                    else:
                        self._remove_vertical_line(col=col)
                elif is_row_m:
                    self._remove_horizontal_line(row=row)
                elif is_col_m:
                    self._remove_vertical_line(col=col)
            return

        if button == 1:
            hit = find_grid_point_hit(self.grid, mx, my, hit_radius, right_click_mode=False)
            if hit is not None:
                self.selected_point = hit
                self.last_touched = hit
                self.dragging = True

    def _handle_mouse_motion(self, ev: pygame.event.Event) -> None:
        if not (self.dragging and self.selected_point is not None and not self.show_image):
            return
        if get_grid_point(self.grid, self.selected_point) is None:
            return
        mx, my = ev.pos
        kind, row, col = self.selected_point
        slide_only = bool(pygame.key.get_mods() & pygame.KMOD_SHIFT)
        if drag_grid_point(self.grid, kind, row, col, mx, my, slide_only=slide_only):
            self.renderer.invalidate_geometry()

    def _handle_mouse_wheel(self, ev: pygame.event.Event) -> None:
        mouse_pos = pygame.mouse.get_pos()
        if self.media_menu_open and self.layout.media_list.collidepoint(mouse_pos):
            max_scroll = max(0, len(self.media_manager.files) - self.layout.visible_media_rows)
            self.media_scroll = max(0, min(max_scroll, self.media_scroll - ev.y))
            return

        if self.calib_menu_open and self.layout.calib_list.collidepoint(mouse_pos):
            max_scroll = max(0, len(self.calib_manager.files) - self.layout.visible_calib_rows)
            self.calib_scroll = max(0, min(max_scroll, self.calib_scroll - ev.y))

    def _update(self) -> None:
        if self.show_image:
            if self.media_manager.update_video_frame(pygame.time.get_ticks()):
                self.renderer.invalidate_frame()

    def _render(self) -> None:
        if self.show_image and self.media_manager.current_frame is not None:
            surface = self.renderer.get_surface(
                self.media_manager.current_frame,
                self.grid,
            )
            self.screen.blit(surface, (0, 0))
        else:
            self.screen.fill(config.COLOR_BG)
            draw_calibration_overlay(
                self.screen,
                self.font,
                self.layout,
                self.grid,
                selected_ref=self.last_touched,
            )

        draw_toolbar(
            self.screen,
            self.font,
            self.layout,
            self.show_image,
            rows=self.grid["rows"],
            cols=self.grid["cols"],
            calib_menu_open=self.calib_menu_open,
            media_menu_open=self.media_menu_open,
        )

        if self.media_menu_open:
            draw_media_panel(
                self.screen,
                self.font,
                self.layout,
                self.media_manager,
                self.media_scroll,
            )
        elif self.calib_menu_open:
            draw_calibration_panel(
                self.screen,
                self.font,
                self.layout,
                self.calib_manager,
                self.calib_scroll,
            )

        if self.toast_message and pygame.time.get_ticks() < self.toast_until_ms:
            draw_toast(self.screen, self.font, self.layout, self.toast_message)

        pygame.display.flip()
