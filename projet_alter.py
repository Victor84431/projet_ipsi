import cv2
import pygame
import sys
import json
import numpy as np
import os
import argparse
import tkinter as tk
from tkinter import filedialog

OUT_JSON = r'C:\Users\victo\Desktop\cours\Inge\Projet\Test_script\proj_points_screen.json'
OUT_NPY = r'C:\Users\victo\Desktop\cours\Inge\Projet\Test_script\proj_screens.npy'
LOAD_JSON = r'C:\Users\victo\Desktop\cours\Inge\Projet\Test_script\proj_points_screen.json'
IMAGE_PATH_LIST = [
    r"C:\Users\victo\Desktop\cours\Inge\Projet\Test_script\mire.png",
    r"C:\Users\victo\Desktop\cours\Inge\Projet\Test_script\ville.png", 
    r"C:\Users\victo\Desktop\cours\Inge\Projet\Test_script\trombinoscope.png",
    r"C:\Users\victo\Desktop\cours\Inge\Projet\Test_script\daveTheTester.jpg",
    r"C:\Users\victo\Desktop\cours\Inge\Projet\Test_script\SubwaySurfer.jpg",
    r"C:\Users\victo\Desktop\cours\Inge\Projet\Test_script\text.png", #5
    r"C:\Users\victo\Desktop\cours\Inge\Projet\Test_script\TEXTIAIA.png"
    ] 
IMAGE_PATH = IMAGE_PATH_LIST[1]
MEDIA_EXTENSIONS = {'.bmp', '.png', '.jpg', '.jpeg', '.mp4'}


def list_media_files(folder):
    return sorted(
        (
            os.path.join(folder, name)
            for name in os.listdir(folder)
            if os.path.isfile(os.path.join(folder, name))
            and os.path.splitext(name)[1].lower() in MEDIA_EXTENSIONS
        ),
        key=lambda path: os.path.basename(path).casefold(),
    )

def save_structure(struct):
    try:
        os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
        with open(OUT_JSON, 'w', encoding='utf-8') as f:
            json.dump(struct, f, indent=2, ensure_ascii=False)
        print('Saved', OUT_JSON)
    except Exception as e:
        print('Save failed:', e)

def load_structure():
    try:
        if os.path.exists(LOAD_JSON):
            with open(LOAD_JSON, 'r', encoding='utf-8') as f:
                struct = json.load(f)
            print('Loaded', LOAD_JSON)
            return struct
        else:
            print('No existing file found at', LOAD_JSON)
            return None
    except Exception as e:
        print('Load failed:', e)
        return None

def parabola_through_three(p0, p1, p2, samples=80, strict=False):
    limit = 1.0 if strict else 1.2
    ts = np.linspace(-limit, limit, samples)
    points = [np.array(point, dtype=float) for point in (p0, p1, p2)]
    return [_parabola_point(points[0], points[1], points[2], t) for t in ts]

def parabola_point(p0, p1, p2, t):
    points = [np.array(point, dtype=float) for point in (p0, p1, p2)]
    return _parabola_point(points[0], points[1], points[2], t)

def _parabola_point(p0, p1, p2, t):
    def L(t, t_i):
        if t_i == -1: return ((t - 0) * (t - 1)) / 2.0
        if t_i == 0:  return -(t + 1) * (t - 1)
        if t_i == 1:  return ((t + 1) * (t - 0)) / 2.0

    x = p0[0] * L(t, -1) + p1[0] * L(t, 0) + p2[0] * L(t, 1)
    y = p0[1] * L(t, -1) + p1[1] * L(t, 0) + p2[1] * L(t, 1)
    return (x, y)

def constrain_control(start, end, point):
    start = np.array(start, dtype=float)
    end = np.array(end, dtype=float)
    point = np.array(point, dtype=float)
    edge = end - start
    length = np.linalg.norm(edge)
    if length < 1e-6:
        return point.tolist()

    perpendicular = np.array([-edge[1], edge[0]]) / length
    midpoint = (start + end) / 2.0
    distance = np.dot(point - midpoint, perpendicular)
    return (midpoint + perpendicular * distance).tolist()

def create_shape(corners, offsets):
    vertices = [[float(p[0]), float(p[1])] for p in corners]
    controls = []
    for i, offset in enumerate(offsets):
        a = np.array(vertices[i], dtype=float)
        b = np.array(vertices[(i + 1) % len(vertices)], dtype=float)
        midpoint = (a + b) / 2.0
        edge = b - a
        perpendicular = np.array([-edge[1], edge[0]])
        norm = np.linalg.norm(perpendicular)
        if norm >= 1e-6:
            perpendicular /= norm
        else:
            perpendicular = np.array([0.0, 0.0])
        controls.append((midpoint + perpendicular * float(offset)).tolist())
    return {
        'vertices': vertices,
        'controls': controls,
        'manual_vertices': [False] * len(vertices),
    }

def load_shape(saved_shape):
    if 'vertices' not in saved_shape:
        return create_shape(saved_shape['corners'], saved_shape['offsets'])

    vertices = [[float(p[0]), float(p[1])] for p in saved_shape['vertices']]
    controls = [[float(p[0]), float(p[1])] for p in saved_shape['controls']]
    manual_vertices = [bool(value) for value in saved_shape['manual_vertices']]
    if len(vertices) < 3 or len(controls) != len(vertices) or len(manual_vertices) != len(vertices):
        raise ValueError('Invalid saved curve: vertices, controls and manual flags must have matching lengths.')
    controls = [
        constrain_control(vertices[i], vertices[(i + 1) % len(vertices)], control)
        for i, control in enumerate(controls)
    ]
    return {
        'vertices': vertices,
        'controls': controls,
        'manual_vertices': manual_vertices,
    }

def split_curve_at_control(shape, index):
    vertices = shape['vertices']
    controls = shape['controls']
    start = vertices[index]
    control = controls[index]
    end = vertices[(index + 1) % len(vertices)]
    left_control = parabola_point(start, control, end, -0.5)
    right_control = parabola_point(start, control, end, 0.5)
    split_vertex = [float(control[0]), float(control[1])]
    left_control = constrain_control(start, split_vertex, left_control)
    right_control = constrain_control(split_vertex, end, right_control)

    vertices.insert(index + 1, split_vertex)
    shape['manual_vertices'].insert(index + 1, True)
    controls[index] = [float(left_control[0]), float(left_control[1])]
    controls.insert(index + 1, [float(right_control[0]), float(right_control[1])])

def merge_curve_at_manual_vertex(shape, index):
    vertices = shape['vertices']
    controls = shape['controls']
    if not shape['manual_vertices'][index]:
        return False

    previous_edge = (index - 1) % len(vertices)
    start = vertices[previous_edge]
    end = vertices[(index + 1) % len(vertices)]
    controls[previous_edge] = constrain_control(start, end, vertices[index])
    del vertices[index]
    del controls[index]
    del shape['manual_vertices'][index]
    return True

def move_shape_point(shape, kind, index, dx, dy):
    if kind == 'vertex':
        vertex = shape['vertices'][index]
        shape['vertices'][index] = [vertex[0] + dx, vertex[1] + dy]
        vertex_count = len(shape['vertices'])
        for edge_index in {(index - 1) % vertex_count, index}:
            shape['controls'][edge_index] = constrain_control(
                shape['vertices'][edge_index],
                shape['vertices'][(edge_index + 1) % vertex_count],
                shape['controls'][edge_index],
            )
        return

    start = shape['vertices'][index]
    end = shape['vertices'][(index + 1) % len(shape['vertices'])]
    control = shape['controls'][index]
    shape['controls'][index] = constrain_control(
        start, end, [control[0] + dx, control[1] + dy]
    )

def sample_shape(shape, samples_per_curve, strict=False):
    vertices = shape['vertices']
    controls = shape['controls']
    loop = []
    for i, control in enumerate(controls):
        curve = parabola_through_three(
            vertices[i], control, vertices[(i + 1) % len(vertices)],
            samples_per_curve, strict=strict,
        )
        loop.extend(curve[:-1])
    return loop

def resample_closed_loop(points, sample_count):
    points = np.asarray(points, dtype=float)
    lengths = np.linalg.norm(np.roll(points, -1, axis=0) - points, axis=1)
    cumulative = np.concatenate(([0.0], np.cumsum(lengths)))
    if cumulative[-1] <= 1e-9:
        return [tuple(points[0])] * sample_count
    distances = np.linspace(0.0, cumulative[-1], sample_count, endpoint=False)
    x = np.interp(distances, cumulative, np.append(points[:, 0], points[0, 0]))
    y = np.interp(distances, cumulative, np.append(points[:, 1], points[0, 1]))
    return list(zip(x, y))

def warp_triangle(img, src_tri, dst_tri, canvas):
    dst_tri_np = np.array(dst_tri, dtype=np.float32)
    r_dst = cv2.boundingRect(np.array([dst_tri_np], dtype=np.int32))
    x, y, w, h = r_dst
    if w <= 0 or h <= 0:
        return
    
    H_canv, W_canv = canvas.shape[:2]
    if x < 0 or y < 0 or x + w > W_canv or y + h > H_canv:
        x1, y1 = max(0, x), max(0, y)
        x2, y2 = min(W_canv, x + w), min(H_canv, y + h)
        w, h = x2 - x1, y2 - y1
        if w <= 0 or h <= 0: return
        dst_tri_cropped = [(p[0] - x1, p[1] - y1) for p in dst_tri]
        x, y = x1, y1
    else:
        dst_tri_cropped = [(p[0] - x, p[1] - y) for p in dst_tri]
        
    src_tri_np = np.array(src_tri, dtype=np.float32)
    matrix = cv2.getAffineTransform(src_tri_np, np.array(dst_tri_cropped, dtype=np.float32))
    
    warped_cropped = cv2.warpAffine(img, matrix, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillConvexPoly(mask, np.array(dst_tri_cropped, dtype=np.int32), 255)
    
    cv2.copyTo(warped_cropped, mask, canvas[y:y+h, x:x+w])

def generer_rendu_donut(image_source, big_shape, small_shape, W, H):
    h_img, w_img = image_source.shape[:2]
    canvas = np.zeros((H, W, 3), dtype=np.uint8)

    image_miroir_horizontal = cv2.flip(image_source, 1)

    MESH_SAMPLES = 15  
    outer_loop = sample_shape(big_shape, MESH_SAMPLES, strict=True)
    inner_loop = sample_shape(small_shape, MESH_SAMPLES, strict=True)
    if len(outer_loop) != len(inner_loop):
        sample_count = max(len(outer_loop), len(inner_loop))
        outer_loop = resample_closed_loop(outer_loop, sample_count)
        inner_loop = resample_closed_loop(inner_loop, sample_count)

    M = len(outer_loop)
    
    for j in range(M):
        next_j = (j + 1) % M
        
        src_x0 = int(j * w_img / M)
        src_x1 = int(next_j * w_img / M)
        if next_j == 0: src_x1 = w_img
            
        src_p0 = (src_x0, 0)
        src_p1 = (src_x1, 0)
        src_p2 = (src_x1, h_img)
        src_p3 = (src_x0, h_img)
        
        dst_p0 = outer_loop[j]
        dst_p1 = outer_loop[next_j]
        dst_p2 = inner_loop[next_j]
        dst_p3 = inner_loop[j]
        
        warp_triangle(image_miroir_horizontal, (src_p0, src_p1, src_p2), (dst_p0, dst_p1, dst_p2), canvas)
        warp_triangle(image_miroir_horizontal, (src_p0, src_p2, src_p3), (dst_p0, dst_p2, dst_p3), canvas)
        
    return canvas

def run():
    parser = argparse.ArgumentParser()
    parser.add_argument('--force-1080', action='store_true', help='Force window to 1920x1080')
    args, _ = parser.parse_known_args()

    pygame.init()
    info = pygame.display.Info()
    W, H = (1920, 1080) if args.force_1080 else (info.current_w, info.current_h)

    flags = pygame.FULLSCREEN
    screen = pygame.display.set_mode((W, H), flags)
    W, H = screen.get_size()
    pygame.display.set_caption('Projet Alter - dual squares')

    clock = pygame.time.Clock()
    font = pygame.font.SysFont(None, 22)

    small_side = int(min(W, H) * 0.25)
    big_side = int(small_side * 1.8)
    cx, cy = W // 2, H // 2
    half_s = small_side // 2
    half_b = big_side // 2

    struct_chargee = load_structure()

    if struct_chargee and 'small' in struct_chargee and 'big' in struct_chargee:
        small_shape = load_shape(struct_chargee['small'])
        big_shape = load_shape(struct_chargee['big'])
    else:
        small_corners = [[cx - half_s, cy - half_s], [cx + half_s, cy - half_s], [cx + half_s, cy + half_s], [cx - half_s, cy + half_s]]
        big_corners = [[cx - half_b, cy - half_b], [cx + half_b, cy - half_b], [cx + half_b, cy + half_b], [cx - half_b, cy + half_b]]
        small_shape = create_shape(small_corners, [0.0] * 4)
        big_shape = create_shape(big_corners, [0.0] * 4)

    def save_shapes():
        save_structure({
            'version': 2,
            'small': small_shape,
            'big': big_shape,
        })

    img_source = None
    current_media_path = None
    video_capture = None
    video_frame_interval_ms = 33
    video_next_frame_at = 0
    media_folder = os.path.dirname(os.path.abspath(IMAGE_PATH))
    media_files = []
    selected_media_index = -1
    media_scroll = 0
    media_menu_open = False
    media_status = ''

    try:
        media_files = list_media_files(media_folder)
    except OSError as exc:
        media_status = f"Impossible de lire le dossier : {exc}"

    def load_media(path, activate=False):
        nonlocal img_source, current_media_path, video_capture
        nonlocal video_frame_interval_ms, video_next_frame_at, show_image, media_status

        extension = os.path.splitext(path)[1].lower()
        candidate_capture = None
        if extension == '.mp4':
            candidate_capture = cv2.VideoCapture(path)
            if not candidate_capture.isOpened():
                candidate_capture.release()
                media_status = f"Impossible d'ouvrir la vidéo : {os.path.basename(path)}"
                return False
            success, frame = candidate_capture.read()
            if not success:
                candidate_capture.release()
                media_status = f"Impossible de lire la vidéo : {os.path.basename(path)}"
                return False
            fps = candidate_capture.get(cv2.CAP_PROP_FPS)
            video_frame_interval_ms = max(1, int(1000 / fps)) if fps > 0 else 33
            img_source = frame
        else:
            frame = cv2.imread(path, cv2.IMREAD_COLOR)
            if frame is None:
                media_status = f"Impossible de lire l'image : {os.path.basename(path)}"
                return False
            img_source = frame
            video_frame_interval_ms = 33

        if video_capture is not None:
            video_capture.release()
        video_capture = candidate_capture
        current_media_path = path
        video_next_frame_at = pygame.time.get_ticks() + video_frame_interval_ms
        media_status = os.path.basename(path)
        if activate:
            show_image = True
        return True

    if os.path.exists(IMAGE_PATH):
        if load_media(IMAGE_PATH):
            selected_media_index = next(
                (index for index, path in enumerate(media_files) if os.path.normcase(path) == os.path.normcase(IMAGE_PATH)),
                -1,
            )
    else:
        media_status = f"Image introuvable : {IMAGE_PATH}"

    selected = None  
    last_touched = None
    dragging = False
    radius = max(6, int(min(W, H) * 0.01))

    # Alignement des boutons en haut à gauche
    btn_w, btn_h = 180, 40
    btn_save_rect = pygame.Rect(20, 20, btn_w, btn_h)
    btn_apply_rect = pygame.Rect(20 + btn_w + 10, 20, btn_w, btn_h)
    btn_media_rect = pygame.Rect(W - 130, 20, 110, 40)
    media_panel_rect = pygame.Rect(W - 380, 72, 360, H - 92)
    media_folder_rect = pygame.Rect(media_panel_rect.x + 14, media_panel_rect.y + 42, media_panel_rect.width - 28, 38)
    media_list_rect = pygame.Rect(
        media_panel_rect.x + 12,
        media_folder_rect.bottom + 10,
        media_panel_rect.width - 24,
        max(0, media_panel_rect.height - 132),
    )
    media_row_height = 34

    show_image = False  

    running = True
    while running:
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT:
                running = False
            elif ev.type == pygame.KEYDOWN:
                if ev.key == pygame.K_ESCAPE:
                    if media_menu_open:
                        media_menu_open = False
                    else:
                        running = False
                elif media_menu_open and ev.key in (pygame.K_UP, pygame.K_DOWN):
                    if media_files:
                        if ev.key == pygame.K_DOWN:
                            selected_media_index = min(selected_media_index + 1, len(media_files) - 1)
                        else:
                            selected_media_index = max(selected_media_index - 1, 0)
                        if selected_media_index < media_scroll:
                            media_scroll = selected_media_index
                        visible_rows = max(1, media_list_rect.height // media_row_height)
                        if selected_media_index >= media_scroll + visible_rows:
                            media_scroll = selected_media_index - visible_rows + 1
                elif media_menu_open and ev.key in (pygame.K_RETURN, pygame.K_KP_ENTER):
                    if 0 <= selected_media_index < len(media_files):
                        if load_media(media_files[selected_media_index], activate=True):
                            pass
                elif ev.key == pygame.K_s:
                    save_shapes()
                elif ev.key in (pygame.K_LEFT, pygame.K_RIGHT, pygame.K_UP, pygame.K_DOWN):
                    if last_touched is not None and not show_image:
                        name, kind, idx = last_touched
                        shape = small_shape if name == 'small' else big_shape
                        distance = 10 if ev.mod & pygame.KMOD_SHIFT else 1
                        dx, dy = {
                            pygame.K_LEFT: (-distance, 0),
                            pygame.K_RIGHT: (distance, 0),
                            pygame.K_UP: (0, -distance),
                            pygame.K_DOWN: (0, distance),
                        }[ev.key]
                        move_shape_point(shape, kind, idx, dx, dy)
            elif ev.type == pygame.MOUSEBUTTONDOWN:
                mx, my = ev.pos
                if btn_media_rect.collidepoint((mx, my)):
                    media_menu_open = not media_menu_open
                    selected = None
                    dragging = False
                    break

                if media_menu_open:
                    if media_folder_rect.collidepoint((mx, my)):
                        root = tk.Tk()
                        root.withdraw()
                        root.attributes('-topmost', True)
                        folder = filedialog.askdirectory(
                            parent=root,
                            title='Choisir le dossier des médias',
                            initialdir=media_folder if os.path.isdir(media_folder) else None,
                        )
                        root.destroy()
                        if folder:
                            try:
                                media_files = list_media_files(folder)
                                media_folder = folder
                                selected_media_index = -1
                                media_scroll = 0
                                media_status = (
                                    f"{len(media_files)} média(s) trouvé(s)"
                                    if media_files
                                    else "Aucun BMP, PNG, JPG ou MP4 dans ce dossier"
                                )
                            except OSError as exc:
                                media_status = f"Impossible de lire le dossier : {exc}"
                        break
                    elif media_list_rect.collidepoint((mx, my)):
                        row = (my - media_list_rect.y) // media_row_height
                        media_index = media_scroll + row
                        if 0 <= media_index < len(media_files):
                            if load_media(media_files[media_index], activate=True):
                                selected_media_index = media_index
                        break
                    else:
                        continue

                if btn_save_rect.collidepoint((mx, my)):
                    save_shapes()
                    break
                elif btn_apply_rect.collidepoint((mx, my)):
                    if img_source is not None: show_image = not show_image
                    break

                # Désactivation de l'édition par drag & drop si l'image est affichée
                if not show_image:
                    shapes = (('small', small_shape), ('big', big_shape))
                    if ev.button == 3:
                        hits = []
                        for name, shape in shapes:
                            for i, point in enumerate(shape['controls']):
                                distance = (point[0] - mx) ** 2 + (point[1] - my) ** 2
                                if distance <= (radius * 2) ** 2:
                                    hits.append((distance, name, 'control', i))
                            for i, point in enumerate(shape['vertices']):
                                distance = (point[0] - mx) ** 2 + (point[1] - my) ** 2
                                if shape['manual_vertices'][i] and distance <= (radius * 2) ** 2:
                                    hits.append((distance, name, 'vertex', i))
                        if hits:
                            _, name, kind, idx = min(hits)
                            shape = small_shape if name == 'small' else big_shape
                            if kind == 'control':
                                split_curve_at_control(shape, idx)
                                last_touched = (name, 'vertex', idx + 1)
                            else:
                                previous_edge = (idx - 1) % len(shape['vertices'])
                                merge_curve_at_manual_vertex(shape, idx)
                                last_touched = (name, 'control', previous_edge)
                        continue

                    for name, shape in shapes:
                        for i, point in enumerate(shape['vertices']):
                            if (point[0] - mx) ** 2 + (point[1] - my) ** 2 <= (radius * 2) ** 2:
                                selected, dragging = (name, 'vertex', i), True
                                last_touched = selected
                                break
                        if dragging: break
                        for i, point in enumerate(shape['controls']):
                            if (point[0] - mx) ** 2 + (point[1] - my) ** 2 <= (radius * 2) ** 2:
                                selected, dragging = (name, 'control', i), True
                                last_touched = selected
                                break
                        if dragging: break
            elif ev.type == pygame.MOUSEMOTION and dragging and selected is not None and not show_image:
                mx, my = ev.pos
                name, kind, idx = selected
                shape = small_shape if name == 'small' else big_shape
                point = shape['vertices'][idx] if kind == 'vertex' else shape['controls'][idx]
                move_shape_point(shape, kind, idx, mx - point[0], my - point[1])
            elif ev.type == pygame.MOUSEWHEEL and media_menu_open:
                if media_list_rect.collidepoint(pygame.mouse.get_pos()):
                    visible_rows = max(1, media_list_rect.height // media_row_height)
                    max_scroll = max(0, len(media_files) - visible_rows)
                    media_scroll = max(0, min(max_scroll, media_scroll - ev.y))
            elif ev.type == pygame.MOUSEBUTTONUP:
                dragging, selected = False, None

        if video_capture is not None and show_image:
            now = pygame.time.get_ticks()
            if now >= video_next_frame_at:
                success, frame = video_capture.read()
                if not success:
                    video_capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    success, frame = video_capture.read()
                if success:
                    img_source = frame
                else:
                    media_status = f"Erreur de lecture vidéo : {os.path.basename(current_media_path)}"
                    video_capture.release()
                    video_capture = None
                video_next_frame_at = now + video_frame_interval_ms

        # Rendu Arrière-plan (Image seule ou écran noir avec points)
        if show_image and img_source is not None:
            donut_bgr = generer_rendu_donut(img_source, big_shape, small_shape, W, H)
            donut_rgb = cv2.cvtColor(donut_bgr, cv2.COLOR_BGR2RGB)
            frame_surface = pygame.image.frombuffer(donut_rgb.tobytes(), (W, H), 'RGB')
            screen.blit(frame_surface, (0, 0))
        else:
            screen.fill((0, 0, 0))

            # On ne dessine les structures de contrôle QUE si show_image est Faux
            for shape, outline_color in ((big_shape, (40, 40, 40)), (small_shape, (80, 80, 80))):
                vertices = shape['vertices']
                pygame.draw.lines(screen, outline_color, True, vertices, 2)
                for i, control in enumerate(shape['controls']):
                    pygame.draw.circle(screen, (40, 120, 255), (int(control[0]), int(control[1])), int(radius // 1.2))
                    curve = parabola_through_three(
                        vertices[i], control, vertices[(i + 1) % len(vertices)],
                        samples=120, strict=False,
                    )
                    if curve:
                        pygame.draw.lines(screen, (220, 30, 30), False, [(int(x), int(y)) for x, y in curve], 2)
                for i, vertex in enumerate(vertices):
                    pygame.draw.circle(screen, (255, 220, 0), (int(vertex[0]), int(vertex[1])), max(5, radius))

            screen.blit(font.render('Click point, then arrows to move (Shift: 10px). Right-click blue: split; added yellow: merge. S: save.', True, (200, 200, 200)), (20, H - 40))

        # UI Boutons (Toujours affichés au premier plan en haut à gauche)
        pygame.draw.rect(screen, (60, 60, 60), btn_save_rect)
        txt_save = font.render('Save matrix', True, (255, 255, 255))
        screen.blit(txt_save, (btn_save_rect.x + (btn_w - txt_save.get_width()) // 2, btn_save_rect.y + (btn_h - txt_save.get_height()) // 2))

        pygame.draw.rect(screen, (60, 60, 60), btn_apply_rect)
        txt_apply = font.render('Hide Image' if show_image else 'Apply Image', True, (255, 255, 255))
        screen.blit(txt_apply, (btn_apply_rect.x + (btn_w - txt_apply.get_width()) // 2, btn_apply_rect.y + (btn_h - txt_apply.get_height()) // 2))

        media_button_surface = pygame.Surface(btn_media_rect.size, pygame.SRCALPHA)
        pygame.draw.rect(media_button_surface, (45, 50, 58, 185), media_button_surface.get_rect())
        screen.blit(media_button_surface, btn_media_rect.topleft)
        pygame.draw.rect(screen, (185, 200, 220), btn_media_rect, 1)
        txt_media = font.render('SOURCE', True, (255, 255, 255))
        screen.blit(
            txt_media,
            (btn_media_rect.centerx - txt_media.get_width() // 2, btn_media_rect.centery - txt_media.get_height() // 2),
        )

        if media_menu_open:
            panel_surface = pygame.Surface(media_panel_rect.size, pygame.SRCALPHA)
            panel_surface.fill((16, 19, 25, 232))
            screen.blit(panel_surface, media_panel_rect.topleft)
            pygame.draw.rect(screen, (90, 100, 115), media_panel_rect, 1)

            title = font.render('Bibliothèque de médias', True, (245, 245, 245))
            screen.blit(title, (media_panel_rect.x + 14, media_panel_rect.y + 12))

            pygame.draw.rect(screen, (55, 65, 78), media_folder_rect)
            folder_label = os.path.basename(os.path.normpath(media_folder)) or media_folder
            folder_text = font.render(f'Dossier : {folder_label}', True, (240, 240, 240))
            screen.blit(folder_text, (media_folder_rect.x + 10, media_folder_rect.y + 10))

            pygame.draw.rect(screen, (10, 12, 16), media_list_rect)
            visible_rows = max(1, media_list_rect.height // media_row_height)
            screen.set_clip(media_list_rect)
            for row, media_index in enumerate(range(media_scroll, min(media_scroll + visible_rows, len(media_files)))):
                row_rect = pygame.Rect(
                    media_list_rect.x,
                    media_list_rect.y + row * media_row_height,
                    media_list_rect.width,
                    media_row_height,
                )
                if media_index == selected_media_index:
                    pygame.draw.rect(screen, (55, 88, 125), row_rect)
                elif row % 2:
                    pygame.draw.rect(screen, (24, 28, 35), row_rect)
                name = os.path.basename(media_files[media_index])
                label = font.render(name, True, (235, 235, 235))
                screen.blit(label, (row_rect.x + 8, row_rect.y + 8))
            screen.set_clip(None)

            status_area = pygame.Rect(
                media_panel_rect.x + 12,
                media_panel_rect.bottom - 62,
                media_panel_rect.width - 24,
                48,
            )
            status_text = font.render(media_status, True, (190, 205, 220))
            screen.set_clip(status_area)
            screen.blit(status_text, (status_area.x, status_area.y + 4))
            screen.set_clip(None)

        pygame.display.flip()
        clock.tick(60)

    if video_capture is not None:
        video_capture.release()
    pygame.quit()

if __name__ == '__main__':
    run()