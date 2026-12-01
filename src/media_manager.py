"""Gestion dynamique des sources médias (images et vidéos) et sélection de dossier."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from src.config import DEFAULT_VIDEO_INTERVAL_MS, MEDIA_EXTENSIONS, VIDEO_EXTENSIONS


def list_media_files(folder: Path) -> list[Path]:
    """Liste les fichiers médias supportés d'un dossier, triés par nom."""
    if not folder.is_dir():
        return []
    return sorted(
        (
            entry
            for entry in folder.iterdir()
            if entry.is_file() and entry.suffix.lower() in MEDIA_EXTENSIONS
        ),
        key=lambda p: p.name.casefold(),
    )


def read_image_unicode_safe(path: Path) -> np.ndarray | None:
    """Lit une image BGR en gérant les chemins contenant des accents sous Windows."""
    try:
        raw_bytes = np.fromfile(str(path), dtype=np.uint8)
        if raw_bytes.size == 0:
            return None
        return cv2.imdecode(raw_bytes, cv2.IMREAD_COLOR)
    except OSError:
        return None


def select_folder_dialog(initial_dir: Path | None = None) -> Path | None:
    """Ouvre une boîte de dialogue système pour choisir un dossier source."""
    try:
        import tkinter as tk
        from tkinter import filedialog
    except ImportError:
        return None

    root = tk.Tk()
    root.withdraw()
    try:
        root.attributes("-topmost", True)
        folder = filedialog.askdirectory(
            parent=root,
            title="Choisir le dossier des médias",
            initialdir=str(initial_dir) if initial_dir and initial_dir.is_dir() else None,
        )
    finally:
        root.destroy()

    return Path(folder) if folder else None


class MediaManager:
    """Centralise le dossier source, la liste des médias et le décodage vidéo."""

    def __init__(self, default_folder: Path) -> None:
        self.folder: Path = default_folder
        self.files: list[Path] = []
        self.selected_index: int = -1
        self.current_path: Path | None = None
        self.current_frame: np.ndarray | None = None
        self.status: str = ""

        self._video_capture: cv2.VideoCapture | None = None
        self._frame_interval_ms: int = DEFAULT_VIDEO_INTERVAL_MS
        self._next_frame_at_ms: int = 0

        self.set_folder(default_folder)

    def set_folder(self, folder: Path) -> bool:
        """Met à jour le dossier source et rafraîchit la liste des médias."""
        try:
            if not folder.is_dir():
                self.folder = folder
                self.files = []
                self.selected_index = -1
                self.status = f"Dossier introuvable : {folder}"
                return False

            self.files = list_media_files(folder)
            self.folder = folder
            self.selected_index = self._find_index(self.current_path)
            self.status = (
                f"{len(self.files)} média(s) trouvé(s)"
                if self.files
                else "Aucun BMP, PNG, JPG ou MP4 dans ce dossier"
            )
            return True
        except OSError as exc:
            self.status = f"Impossible de lire le dossier : {exc}"
            return False

    def load_initial_media(self, preferred_path: Path | None = None, now_ms: int = 0) -> bool:
        """Charge le média demandé, ou à défaut le premier média disponible du dossier."""
        if preferred_path is not None:
            resolved = preferred_path
            if not resolved.is_absolute() and not resolved.exists():
                resolved = self.folder / preferred_path
            if resolved.is_file():
                if resolved.parent.resolve() != self.folder.resolve():
                    self.set_folder(resolved.parent)
                return self.load_media(resolved, now_ms=now_ms)
            self.status = f"Média introuvable : {preferred_path}"
            return False

        if not self.files:
            return False

        return self.load_index(0, now_ms=now_ms)

    def load_index(self, index: int, now_ms: int = 0) -> bool:
        """Charge le média situé à l'index donné dans la liste courante."""
        if not (0 <= index < len(self.files)):
            return False
        if self.load_media(self.files[index], now_ms=now_ms):
            self.selected_index = index
            return True
        return False

    def load_media(self, path: Path, now_ms: int = 0) -> bool:
        """Charge une image ou initialise la lecture d'une vidéo."""
        extension = path.suffix.lower()
        candidate_capture: cv2.VideoCapture | None = None

        if extension in VIDEO_EXTENSIONS:
            candidate_capture = cv2.VideoCapture(str(path))
            if not candidate_capture.isOpened():
                candidate_capture.release()
                self.status = f"Impossible d'ouvrir la vidéo : {path.name}"
                return False

            success, frame = candidate_capture.read()
            if not success or frame is None:
                candidate_capture.release()
                self.status = f"Impossible de lire la vidéo : {path.name}"
                return False

            fps = float(candidate_capture.get(cv2.CAP_PROP_FPS))
            interval_ms = max(1, int(1000.0 / fps)) if fps > 0 else DEFAULT_VIDEO_INTERVAL_MS
            loaded_frame = frame
        else:
            loaded_frame = read_image_unicode_safe(path)
            if loaded_frame is None:
                self.status = f"Impossible de lire l'image : {path.name}"
                return False
            interval_ms = DEFAULT_VIDEO_INTERVAL_MS

        self.release()
        self._video_capture = candidate_capture
        self._frame_interval_ms = interval_ms
        self._next_frame_at_ms = now_ms + interval_ms
        self.current_frame = loaded_frame
        self.current_path = path
        self.selected_index = self._find_index(path)
        self.status = path.name
        return True

    def update_video_frame(self, now_ms: int) -> bool:
        """Décode la frame suivante si une vidéo est active. Retourne True si mise à jour."""
        if self._video_capture is None or now_ms < self._next_frame_at_ms:
            return False

        success, frame = self._video_capture.read()
        if not success:
            self._video_capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
            success, frame = self._video_capture.read()

        if success and frame is not None:
            self.current_frame = frame
            self._next_frame_at_ms = now_ms + self._frame_interval_ms
            return True

        name = self.current_path.name if self.current_path else "vidéo"
        self.status = f"Erreur de lecture vidéo : {name}"
        self.release()
        return False

    def release(self) -> None:
        """Libère les ressources OpenCV si une vidéo est ouverte."""
        if self._video_capture is not None:
            self._video_capture.release()
            self._video_capture = None

    def _find_index(self, path: Path | None) -> int:
        if path is None:
            return -1
        target = path.resolve()
        for idx, candidate in enumerate(self.files):
            if candidate.resolve() == target:
                return idx
        return -1
