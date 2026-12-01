"""Boucle principale et gestion des interactions de l'application de projection."""

from __future__ import annotations

from pathlib import Path

import pygame

from src import config
from src.geometry import (
    ShapeDict,
    create_default_shapes,
    find_point_hit,
    merge_curve_at_manual_vertex,
    move_shape_point,
    split_curve_at_control,
)
from src.media_manager import MediaManager, select_folder_dialog
from src.renderer import DonutRenderer
from src.storage import load_calibration, save_calibration
from src.ui import UILayout, draw_calibration_overlay, draw_media_panel, draw_toolbar


class ProjectionApp:
    """Orchestre la calibration interactive et la projection déformée temps réel."""

    def __init__(
        self,
        *,
        sources_dir: Path = config.SOURCES_DIR,
        calibration_path: Path = config.DEFAULT_CALIBRATION_PATH,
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
        width, height = self.screen.get_size()
        pygame.display.set_caption(config.WINDOW_TITLE)

        self.clock = pygame.time.Clock()
        self.font = pygame.font.SysFont(None, 22)
        self.layout = UILayout.from_screen_size(width, height)
        self.renderer = DonutRenderer(width, height)

        self.shapes: dict[str, ShapeDict] = self._init_shapes(width, height)
        self.media_manager = MediaManager(sources_dir)
        self.media_manager.load_initial_media(
            preferred_path=initial_media,
            now_ms=pygame.time.get_ticks(),
        )

        self.show_image: bool = False
        self.media_menu_open: bool = False
        self.media_scroll: int = 0

        self.selected_point: tuple[str, str, int] | None = None
        self.last_touched: tuple[str, str, int] | None = None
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

    def _init_shapes(self, width: int, height: int) -> dict[str, ShapeDict]:
        loaded = load_calibration(self.calibration_path)
        if loaded is not None:
            small_shape, big_shape = loaded
        else:
            small_shape, big_shape = create_default_shapes(width, height)
        return {"small": small_shape, "big": big_shape}

    def save_shapes(self) -> None:
        save_calibration(self.calibration_path, self.shapes["small"], self.shapes["big"])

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
            if self.media_menu_open:
                self.media_menu_open = False
            else:
                self.running = False
            return

        if self.media_menu_open and ev.key in (pygame.K_UP, pygame.K_DOWN):
            self._navigate_media_list(step=1 if ev.key == pygame.K_DOWN else -1)
            return

        if self.media_menu_open and ev.key in (pygame.K_RETURN, pygame.K_KP_ENTER):
            idx = self.media_manager.selected_index
            if self.media_manager.load_index(idx, now_ms=pygame.time.get_ticks()):
                self.show_image = True
                self.renderer.invalidate()
            return

        if ev.key == pygame.K_s:
            self.save_shapes()
            return

        if (
            ev.key in (pygame.K_LEFT, pygame.K_RIGHT, pygame.K_UP, pygame.K_DOWN)
            and self.last_touched is not None
            and not self.show_image
        ):
            name, kind, idx = self.last_touched
            distance = 10 if ev.mod & pygame.KMOD_SHIFT else 1
            dx, dy = {
                pygame.K_LEFT: (-distance, 0),
                pygame.K_RIGHT: (distance, 0),
                pygame.K_UP: (0, -distance),
                pygame.K_DOWN: (0, distance),
            }[ev.key]
            move_shape_point(self.shapes[name], kind, idx, dx, dy)
            self.renderer.invalidate()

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

    def _handle_mouse_down(self, ev: pygame.event.Event) -> None:
        mx, my = ev.pos

        if ev.button == 1 and self.layout.btn_media.collidepoint((mx, my)):
            self.media_menu_open = not self.media_menu_open
            self.selected_point = None
            self.dragging = False
            return

        if self.media_menu_open:
            if ev.button == 1:
                self._handle_media_panel_click(mx, my)
            return

        if ev.button == 1 and self.layout.btn_save.collidepoint((mx, my)):
            self.save_shapes()
            return

        if ev.button == 1 and self.layout.btn_apply.collidepoint((mx, my)):
            if self.media_manager.current_frame is not None:
                self.show_image = not self.show_image
            return

        if not self.show_image:
            self._handle_edit_click(mx, my, ev.button)

    def _handle_media_panel_click(self, mx: int, my: int) -> None:
        if self.layout.media_folder_btn.collidepoint((mx, my)):
            chosen = select_folder_dialog(self.media_manager.folder)
            if chosen is not None:
                self.media_manager.set_folder(chosen)
                self.media_scroll = 0
            return

        if self.layout.media_list.collidepoint((mx, my)):
            row = (my - self.layout.media_list.y) // self.layout.media_row_height
            media_index = self.media_scroll + row
            if self.media_manager.load_index(media_index, now_ms=pygame.time.get_ticks()):
                self.show_image = True
                self.renderer.invalidate()

    def _handle_edit_click(self, mx: int, my: int, button: int) -> None:
        hit_radius = self.layout.point_radius * 2

        if button == 3:
            hit = find_point_hit(self.shapes, mx, my, hit_radius, right_click_mode=True)
            if hit is None:
                return
            name, kind, idx = hit
            shape = self.shapes[name]
            if kind == "control":
                split_curve_at_control(shape, idx)
                self.last_touched = (name, "vertex", idx + 1)
            else:
                previous_edge = (idx - 1) % len(shape["vertices"])
                merge_curve_at_manual_vertex(shape, idx)
                self.last_touched = (name, "control", previous_edge)
            self.renderer.invalidate()
            return

        if button == 1:
            hit = find_point_hit(self.shapes, mx, my, hit_radius, right_click_mode=False)
            if hit is not None:
                self.selected_point = hit
                self.last_touched = hit
                self.dragging = True

    def _handle_mouse_motion(self, ev: pygame.event.Event) -> None:
        if not (self.dragging and self.selected_point is not None and not self.show_image):
            return
        mx, my = ev.pos
        name, kind, idx = self.selected_point
        shape = self.shapes[name]
        point = shape["vertices"][idx] if kind == "vertex" else shape["controls"][idx]
        move_shape_point(shape, kind, idx, mx - point[0], my - point[1])
        self.renderer.invalidate()

    def _handle_mouse_wheel(self, ev: pygame.event.Event) -> None:
        if not self.media_menu_open:
            return
        if self.layout.media_list.collidepoint(pygame.mouse.get_pos()):
            max_scroll = max(0, len(self.media_manager.files) - self.layout.visible_media_rows)
            self.media_scroll = max(0, min(max_scroll, self.media_scroll - ev.y))

    def _update(self) -> None:
        if self.show_image:
            if self.media_manager.update_video_frame(pygame.time.get_ticks()):
                self.renderer.invalidate()

    def _render(self) -> None:
        if self.show_image and self.media_manager.current_frame is not None:
            surface = self.renderer.get_surface(
                self.media_manager.current_frame,
                self.shapes["big"],
                self.shapes["small"],
            )
            self.screen.blit(surface, (0, 0))
        else:
            self.screen.fill(config.COLOR_BG)
            draw_calibration_overlay(
                self.screen,
                self.font,
                self.layout,
                self.shapes["big"],
                self.shapes["small"],
            )

        draw_toolbar(self.screen, self.font, self.layout, self.show_image)

        if self.media_menu_open:
            draw_media_panel(
                self.screen,
                self.font,
                self.layout,
                self.media_manager,
                self.media_scroll,
            )

        pygame.display.flip()
