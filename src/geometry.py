"""Calculs géométriques : grille 2D annulaire, paraboles de Lagrange et édition."""

from __future__ import annotations

from typing import Any

import numpy as np

from src.config import (
    CONTROL_T_MAX,
    CONTROL_T_MIN,
    MIN_HORIZONTAL_LINES,
    MIN_VERTICAL_LINES,
)

Point2D = tuple[float, float]
GridDict = dict[str, Any]
ShapeDict = dict[str, Any]
PointRef = tuple[str, int, int]  # (kind, row, col) with kind in {"vertex", "h_control", "v_control"}


def _parabola_point_arr(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, t: float) -> np.ndarray:
    """Évalue la parabole de Lagrange passant par p0 (t=-1), p1 (t=0) et p2 (t=1)."""
    l_neg = (t * (t - 1.0)) / 2.0
    l_zero = -(t + 1.0) * (t - 1.0)
    l_pos = ((t + 1.0) * t) / 2.0
    return p0 * l_neg + p1 * l_zero + p2 * l_pos


def parabola_point(p0, p1, p2, t: float) -> Point2D:
    """Point unique sur la parabole définie par 3 points pour t dans [-1, 1]."""
    arr = _parabola_point_arr(
        np.asarray(p0, dtype=float),
        np.asarray(p1, dtype=float),
        np.asarray(p2, dtype=float),
        t,
    )
    return (float(arr[0]), float(arr[1]))


def parabola_eval_vec(p0, p1, p2, s_values: np.ndarray) -> np.ndarray:
    """Évalue vectoriellement une parabole pour s dans [0, 1] (retourne shape (N, 2))."""
    t = 2.0 * np.asarray(s_values, dtype=float) - 1.0
    l_neg = (t * (t - 1.0)) * 0.5
    l_zero = -(t + 1.0) * (t - 1.0)
    l_pos = ((t + 1.0) * t) * 0.5

    p0_a = np.asarray(p0, dtype=float)
    p1_a = np.asarray(p1, dtype=float)
    p2_a = np.asarray(p2, dtype=float)
    return l_neg[:, None] * p0_a + l_zero[:, None] * p1_a + l_pos[:, None] * p2_a


def parabola_through_three(p0, p1, p2, samples: int = 40, strict: bool = True) -> list[Point2D]:
    """Échantillonne une parabole passant par 3 points."""
    limit = 1.0 if strict else 1.15
    ts = np.linspace(-limit, limit, samples)
    p0_a = np.asarray(p0, dtype=float)
    p1_a = np.asarray(p1, dtype=float)
    p2_a = np.asarray(p2, dtype=float)
    l_neg = (ts * (ts - 1.0)) * 0.5
    l_zero = -(ts + 1.0) * (ts - 1.0)
    l_pos = ((ts + 1.0) * ts) * 0.5
    pts = l_neg[:, None] * p0_a + l_zero[:, None] * p1_a + l_pos[:, None] * p2_a
    return [(float(x), float(y)) for x, y in pts]


def constrain_control(start, end, point) -> list[float]:
    """Projette un sommet de courbure (apex) sur la médiatrice du segment [start, end]."""
    start_arr = np.asarray(start, dtype=float)
    end_arr = np.asarray(end, dtype=float)
    point_arr = np.asarray(point, dtype=float)

    edge = end_arr - start_arr
    length = float(np.linalg.norm(edge))
    if length < 1e-6:
        return point_arr.tolist()

    perpendicular = np.array([-edge[1], edge[0]], dtype=float) / length
    midpoint = (start_arr + end_arr) * 0.5
    distance = float(np.dot(point_arr - midpoint, perpendicular))
    return (midpoint + perpendicular * distance).tolist()


def midpoint_2d(p0, p1) -> list[float]:
    """Milieu de deux points 2D."""
    return [(float(p0[0]) + float(p1[0])) * 0.5, (float(p0[1]) + float(p1[1])) * 0.5]


def _clamp_control_t(t: float) -> float:
    return float(np.clip(float(t), CONTROL_T_MIN, CONTROL_T_MAX))


def _segment_basis(start, end) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Retourne (p0, midpoint, tangent, normal, length) du segment [start, end]."""
    p0 = np.asarray(start, dtype=float)
    p2 = np.asarray(end, dtype=float)
    edge = p2 - p0
    length = float(np.linalg.norm(edge))
    midpoint = (p0 + p2) * 0.5
    if length < 1e-6:
        return p0, midpoint, np.array([1.0, 0.0]), np.array([0.0, 1.0]), 0.0
    tangent = edge / length
    normal = np.array([-edge[1], edge[0]], dtype=float) / length
    return p0, midpoint, tangent, normal, length


def control_point_on_curve(start, apex, end, param_s: float) -> list[float]:
    """Position 2D du point de contrôle glissant sur la parabole (param_s dans [0, 1])."""
    x, y = parabola_point(start, apex, end, 2.0 * float(param_s) - 1.0)
    return [x, y]


def get_h_control_pos(grid: GridDict, row: int, col: int) -> list[float]:
    """Position écran du point de contrôle horizontal (bleu foncé) sur la courbe rouge."""
    cols = grid["cols"]
    return control_point_on_curve(
        grid["vertices"][row][col],
        grid["h_controls"][row][col],
        grid["vertices"][row][(col + 1) % cols],
        grid["h_control_u"][row][col],
    )


def get_v_control_pos(grid: GridDict, row: int, col: int) -> list[float]:
    """Position écran du point de contrôle vertical (cyan) sur la courbe verte."""
    return control_point_on_curve(
        grid["vertices"][row][col],
        grid["v_controls"][row][col],
        grid["vertices"][row + 1][col],
        grid["v_control_t"][row][col],
    )


def _solve_control_from_target(
    start,
    end,
    old_apex,
    old_param: float,
    target_xy,
    *,
    slide_only: bool = False,
) -> tuple[list[float], float, bool]:
    """Met à jour (apex, param_s) à partir d'une cible écran (ex. curseur souris).

    - La courbe est entièrement définie par la hauteur perpendiculaire H de `apex` :
      y_perp(s) = 4 * H * s * (1 - s).
    - Glisser le long de la courbe change uniquement `param_s` (H reste invariant).
    - Modifier la hauteur par rapport à la corde met à jour `H` pour que la courbe
      passe exactement par le point cible.
    - Si `slide_only=True`, H est verrouillé : seule la translation sur la courbe change.
    """
    p0, midpoint, tangent, normal, length = _segment_basis(start, end)
    if length < 1e-6:
        return [float(old_apex[0]), float(old_apex[1])], _clamp_control_t(old_param), False

    target = np.asarray(target_xy, dtype=float)
    new_param = _clamp_control_t(float(np.dot(target - p0, tangent)) / length)

    if slide_only:
        return [float(old_apex[0]), float(old_apex[1])], new_param, False

    h_target = float(np.dot(target - p0, normal))
    factor = 4.0 * new_param * (1.0 - new_param)
    new_height = h_target / factor
    new_apex = (midpoint + normal * new_height).tolist()
    changed = (
        abs(new_apex[0] - float(old_apex[0])) > 1e-6
        or abs(new_apex[1] - float(old_apex[1])) > 1e-6
    )
    return new_apex, new_param, changed


def _step_control_local(
    start,
    end,
    old_apex,
    old_param: float,
    dx: float,
    dy: float,
) -> tuple[list[float], float, bool]:
    """Déplace un point de contrôle par pas (flèches) en découplant translation et hauteur.

    - La composante tangentielle translate le point sur la courbe sans modifier la courbure.
    - La composante normale modifie uniquement la hauteur (équation de la courbe).
    """
    _, midpoint, tangent, normal, length = _segment_basis(start, end)
    if length < 1e-6:
        return [float(old_apex[0]), float(old_apex[1])], _clamp_control_t(old_param), False

    delta = np.array([dx, dy], dtype=float)
    ds = float(np.dot(delta, tangent))
    dn = float(np.dot(delta, normal))

    new_param = _clamp_control_t(float(old_param) + ds / length)
    if abs(dn) < 1e-9:
        return [float(old_apex[0]), float(old_apex[1])], new_param, False

    old_height = float(np.dot(np.asarray(old_apex, dtype=float) - midpoint, normal))
    new_apex = (midpoint + normal * (old_height + dn)).tolist()
    return new_apex, new_param, True


def evaluate_coons_cell(
    grid: GridDict,
    row: int,
    col: int,
    sub_u: int,
    sub_v: int,
) -> np.ndarray:
    """Évalue un patch de Coons bilinéaire sur la cellule (row, col).

    Retourne un tableau de forme (sub_v + 1, sub_u + 1, 2) contenant les coordonnées écran.
    """
    cols = grid["cols"]
    next_c = (col + 1) % cols

    p00 = np.asarray(grid["vertices"][row][col], dtype=float)
    p10 = np.asarray(grid["vertices"][row][next_c], dtype=float)
    p01 = np.asarray(grid["vertices"][row + 1][col], dtype=float)
    p11 = np.asarray(grid["vertices"][row + 1][next_c], dtype=float)

    s = np.linspace(0.0, 1.0, sub_u + 1)
    t = np.linspace(0.0, 1.0, sub_v + 1)

    top = parabola_eval_vec(p00, grid["h_controls"][row][col], p10, s)          # (sub_u+1, 2)
    bottom = parabola_eval_vec(p01, grid["h_controls"][row + 1][col], p11, s)   # (sub_u+1, 2)
    left = parabola_eval_vec(p00, grid["v_controls"][row][col], p01, t)         # (sub_v+1, 2)
    right = parabola_eval_vec(p10, grid["v_controls"][row][next_c], p11, t)     # (sub_v+1, 2)

    S = s[None, :, None]  # (1, sub_u+1, 1)
    T = t[:, None, None]  # (sub_v+1, 1, 1)

    ruled_v = (1.0 - T) * top[None, :, :] + T * bottom[None, :, :]
    ruled_u = (1.0 - S) * left[:, None, :] + S * right[:, None, :]
    bilinear = (
        (1.0 - S) * (1.0 - T) * p00
        + S * (1.0 - T) * p10
        + (1.0 - S) * T * p01
        + S * T * p11
    )
    return ruled_v + ruled_u - bilinear


def _coons_cell_point(grid: GridDict, row: int, col: int, s: float, t: float) -> list[float]:
    """Point du patch de Coons de la cellule (row, col) évalué en (s, t) dans [0, 1]^2."""
    cols = grid["cols"]
    next_c = (col + 1) % cols

    p00 = np.asarray(grid["vertices"][row][col], dtype=float)
    p10 = np.asarray(grid["vertices"][row][next_c], dtype=float)
    p01 = np.asarray(grid["vertices"][row + 1][col], dtype=float)
    p11 = np.asarray(grid["vertices"][row + 1][next_c], dtype=float)

    top_s = _parabola_point_arr(
        p00, np.asarray(grid["h_controls"][row][col], dtype=float), p10, 2.0 * s - 1.0
    )
    bot_s = _parabola_point_arr(
        p01, np.asarray(grid["h_controls"][row + 1][col], dtype=float), p11, 2.0 * s - 1.0
    )
    left_t = _parabola_point_arr(
        p00, np.asarray(grid["v_controls"][row][col], dtype=float), p01, 2.0 * t - 1.0
    )
    right_t = _parabola_point_arr(
        p10, np.asarray(grid["v_controls"][row][next_c], dtype=float), p11, 2.0 * t - 1.0
    )

    ruled_v = (1.0 - t) * top_s + t * bot_s
    ruled_u = (1.0 - s) * left_t + s * right_t
    bilinear = (
        (1.0 - s) * (1.0 - t) * p00
        + s * (1.0 - t) * p10
        + (1.0 - s) * t * p01
        + s * t * p11
    )
    pt = ruled_v + ruled_u - bilinear
    return [float(pt[0]), float(pt[1])]


def create_default_grid(
    width: int,
    height: int,
    rows: int = 2,
    cols: int = 4,
) -> GridDict:
    """Crée une grille annulaire concentrique par défaut (rows anneaux x cols rayons)."""
    rows = max(MIN_HORIZONTAL_LINES, int(rows))
    cols = max(MIN_VERTICAL_LINES, int(cols))

    small_half = int(min(width, height) * 0.125)
    big_half = int(small_half * 1.8)
    cx, cy = float(width) * 0.5, float(height) * 0.5

    row_v = np.linspace(0.0, 1.0, rows).tolist()
    col_u = np.linspace(0.0, 1.0, cols, endpoint=False).tolist()

    # Par défaut pour 4 colonnes : carré aligné sur les axes (comme la version initiale)
    if cols == 4:
        base_dirs = [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)]
    else:
        angles = np.linspace(-0.75 * np.pi, 1.25 * np.pi, cols, endpoint=False)
        base_dirs = [(float(np.cos(a)), float(np.sin(a))) for a in angles]

    vertices: list[list[list[float]]] = []
    for v in row_v:
        radius = big_half + v * (small_half - big_half)
        row_pts = [[cx + dx * radius, cy + dy * radius] for dx, dy in base_dirs]
        vertices.append(row_pts)

    h_controls: list[list[list[float]]] = [
        [midpoint_2d(vertices[r][c], vertices[r][(c + 1) % cols]) for c in range(cols)]
        for r in range(rows)
    ]
    v_controls: list[list[list[float]]] = [
        [midpoint_2d(vertices[r][c], vertices[r + 1][c]) for c in range(cols)]
        for r in range(rows - 1)
    ]

    return {
        "rows": rows,
        "cols": cols,
        "row_v": row_v,
        "col_u": col_u,
        "vertices": vertices,
        "h_controls": h_controls,
        "v_controls": v_controls,
        "h_control_u": [[0.5] * cols for _ in range(rows)],
        "v_control_t": [[0.5] * cols for _ in range(rows - 1)],
        "row_manual": [0 < r < rows - 1 for r in range(rows)],
        "col_manual": [False] * cols,
    }


def _normalize_legacy_shape(saved_shape: ShapeDict) -> ShapeDict:
    """Normalise une forme v1/v2 (small ou big) pour la migration vers la grille v3."""
    if "vertices" not in saved_shape:
        corners = [[float(p[0]), float(p[1])] for p in saved_shape["corners"]]
        offsets = saved_shape["offsets"]
        controls: list[list[float]] = []
        for i, offset in enumerate(offsets):
            a = np.asarray(corners[i], dtype=float)
            b = np.asarray(corners[(i + 1) % len(corners)], dtype=float)
            mid = (a + b) * 0.5
            edge = b - a
            perp = np.array([-edge[1], edge[0]], dtype=float)
            norm = float(np.linalg.norm(perp))
            perp = perp / norm if norm >= 1e-6 else np.zeros(2, dtype=float)
            controls.append((mid + perp * float(offset)).tolist())
        return {
            "vertices": corners,
            "controls": controls,
            "manual_vertices": [False] * len(corners),
        }

    vertices = [[float(p[0]), float(p[1])] for p in saved_shape["vertices"]]
    controls = [[float(p[0]), float(p[1])] for p in saved_shape["controls"]]
    manual = [bool(v) for v in saved_shape.get("manual_vertices", [False] * len(vertices))]
    constrained = [
        constrain_control(vertices[i], vertices[(i + 1) % len(vertices)], controls[i])
        for i in range(len(vertices))
    ]
    return {"vertices": vertices, "controls": constrained, "manual_vertices": manual}


def _sample_legacy_loop_with_fractions(
    shape: ShapeDict, samples_per_seg: int = 32
) -> tuple[np.ndarray, np.ndarray, list[float]]:
    """Échantillonne une courbe fermée v2 et renvoie (points, abscisses_norm, fracs_sommets)."""
    vertices = shape["vertices"]
    controls = shape["controls"]
    n = len(vertices)
    pts_list: list[np.ndarray] = []
    vertex_indices: list[int] = []

    for i in range(n):
        vertex_indices.append(len(pts_list))
        seg = parabola_eval_vec(
            vertices[i], controls[i], vertices[(i + 1) % n], np.linspace(0.0, 1.0, samples_per_seg)
        )
        pts_list.extend(seg[:-1])

    pts = np.asarray(pts_list, dtype=float)
    seg_lens = np.linalg.norm(np.roll(pts, -1, axis=0) - pts, axis=1)
    cum = np.concatenate(([0.0], np.cumsum(seg_lens)))
    total = float(cum[-1]) if cum[-1] > 1e-9 else 1.0
    cum_norm = cum / total
    vertex_fracs = [float(cum_norm[idx]) for idx in vertex_indices]
    return pts, cum_norm, vertex_fracs


def _eval_loop_at_frac(pts: np.ndarray, cum_norm: np.ndarray, frac: float) -> list[float]:
    """Interpole un point sur une courbe fermée échantillonnée pour frac dans [0, 1]."""
    f = float(frac) % 1.0
    x = float(np.interp(f, cum_norm, np.append(pts[:, 0], pts[0, 0])))
    y = float(np.interp(f, cum_norm, np.append(pts[:, 1], pts[0, 1])))
    return [x, y]


def grid_from_legacy_shapes(small_raw: ShapeDict, big_raw: ShapeDict) -> GridDict:
    """Convertit un ancien fichier de calibration v1/v2 (small + big) en grille v3."""
    small = _normalize_legacy_shape(small_raw)
    big = _normalize_legacy_shape(big_raw)

    n_big = len(big["vertices"])
    n_small = len(small["vertices"])

    if n_big == n_small and n_big >= MIN_VERTICAL_LINES:
        cols = n_big
        outer_v = big["vertices"]
        outer_c = big["controls"]
        inner_v = small["vertices"]
        inner_c = small["controls"]
        col_u = [c / cols for c in range(cols)]
        col_manual = [
            bool(big["manual_vertices"][c] or small["manual_vertices"][c])
            for c in range(cols)
        ]
    elif n_big > n_small:
        cols = n_big
        outer_v = big["vertices"]
        outer_c = big["controls"]
        _, _, big_fracs = _sample_legacy_loop_with_fractions(big)
        s_pts, s_cum, _ = _sample_legacy_loop_with_fractions(small)
        inner_v = [_eval_loop_at_frac(s_pts, s_cum, f) for f in big_fracs]
        inner_c = []
        for c in range(cols):
            f0 = big_fracs[c]
            f1 = big_fracs[c + 1] if c + 1 < cols else 1.0
            mid_pt = _eval_loop_at_frac(s_pts, s_cum, 0.5 * (f0 + f1))
            inner_c.append(constrain_control(inner_v[c], inner_v[(c + 1) % cols], mid_pt))
        col_u = big_fracs
        col_manual = [bool(v) for v in big["manual_vertices"]]
    else:
        cols = n_small
        inner_v = small["vertices"]
        inner_c = small["controls"]
        _, _, small_fracs = _sample_legacy_loop_with_fractions(small)
        b_pts, b_cum, _ = _sample_legacy_loop_with_fractions(big)
        outer_v = [_eval_loop_at_frac(b_pts, b_cum, f) for f in small_fracs]
        outer_c = []
        for c in range(cols):
            f0 = small_fracs[c]
            f1 = small_fracs[c + 1] if c + 1 < cols else 1.0
            mid_pt = _eval_loop_at_frac(b_pts, b_cum, 0.5 * (f0 + f1))
            outer_c.append(constrain_control(outer_v[c], outer_v[(c + 1) % cols], mid_pt))
        col_u = small_fracs
        col_manual = [bool(v) for v in small["manual_vertices"]]

    v_controls = [[midpoint_2d(outer_v[c], inner_v[c]) for c in range(cols)]]
    return {
        "rows": 2,
        "cols": cols,
        "row_v": [0.0, 1.0],
        "col_u": col_u,
        "vertices": [outer_v, inner_v],
        "h_controls": [outer_c, inner_c],
        "v_controls": v_controls,
        "h_control_u": [[0.5] * cols for _ in range(2)],
        "v_control_t": [[0.5] * cols],
        "row_manual": [False, False],
        "col_manual": col_manual,
    }


def normalize_loaded_grid(saved_grid: GridDict) -> GridDict:
    """Valide et normalise une grille v3 chargée depuis un fichier JSON."""
    rows = int(saved_grid["rows"])
    cols = int(saved_grid["cols"])
    if rows < MIN_HORIZONTAL_LINES or cols < MIN_VERTICAL_LINES:
        raise ValueError(
            f"Grille invalide : au moins {MIN_HORIZONTAL_LINES} lignes H et {MIN_VERTICAL_LINES} lignes V."
        )

    vertices = [
        [[float(pt[0]), float(pt[1])] for pt in row]
        for row in saved_grid["vertices"]
    ]
    if len(vertices) != rows or any(len(row) != cols for row in vertices):
        raise ValueError("Dimensions de 'vertices' incohérentes avec rows/cols.")

    raw_h = saved_grid["h_controls"]
    if len(raw_h) != rows or any(len(row) != cols for row in raw_h):
        raise ValueError("Dimensions de 'h_controls' incohérentes avec rows/cols.")
    h_controls = [
        [
            constrain_control(vertices[r][c], vertices[r][(c + 1) % cols], raw_h[r][c])
            for c in range(cols)
        ]
        for r in range(rows)
    ]

    raw_v = saved_grid["v_controls"]
    if len(raw_v) != rows - 1 or any(len(row) != cols for row in raw_v):
        raise ValueError("Dimensions de 'v_controls' incohérentes avec rows/cols.")
    v_controls = [
        [
            constrain_control(vertices[r][c], vertices[r + 1][c], raw_v[r][c])
            for c in range(cols)
        ]
        for r in range(rows - 1)
    ]

    raw_hu = saved_grid.get("h_control_u")
    if raw_hu is None:
        h_control_u = [[0.5] * cols for _ in range(rows)]
    else:
        if len(raw_hu) != rows or any(len(row) != cols for row in raw_hu):
            raise ValueError("Dimensions de 'h_control_u' incohérentes avec rows/cols.")
        h_control_u = [[_clamp_control_t(v) for v in row] for row in raw_hu]

    raw_vt = saved_grid.get("v_control_t")
    if raw_vt is None:
        v_control_t = [[0.5] * cols for _ in range(rows - 1)]
    else:
        if len(raw_vt) != rows - 1 or any(len(row) != cols for row in raw_vt):
            raise ValueError("Dimensions de 'v_control_t' incohérentes avec rows/cols.")
        v_control_t = [[_clamp_control_t(v) for v in row] for row in raw_vt]

    row_v = [float(v) for v in saved_grid.get("row_v", np.linspace(0.0, 1.0, rows))]
    col_u = [float(u) for u in saved_grid.get("col_u", np.linspace(0.0, 1.0, cols, endpoint=False))]
    if len(row_v) != rows or len(col_u) != cols:
        raise ValueError("Tailles de row_v ou col_u invalides.")

    row_manual = [bool(v) for v in saved_grid.get("row_manual", [0 < r < rows - 1 for r in range(rows)])]
    col_manual = [bool(v) for v in saved_grid.get("col_manual", [False] * cols)]
    if len(row_manual) != rows or len(col_manual) != cols:
        raise ValueError("Tailles de row_manual ou col_manual invalides.")

    # Les anneaux extrêmes restent protégés
    row_manual[0] = False
    row_manual[-1] = False

    return {
        "rows": rows,
        "cols": cols,
        "row_v": row_v,
        "col_u": col_u,
        "vertices": vertices,
        "h_controls": h_controls,
        "v_controls": v_controls,
        "h_control_u": h_control_u,
        "v_control_t": v_control_t,
        "row_manual": row_manual,
        "col_manual": col_manual,
    }


def insert_horizontal_line(grid: GridDict, after_row: int | None = None) -> int:
    """Insère une nouvelle ligne brisée horizontale (anneau) au niveau des points cyan."""
    rows = grid["rows"]
    cols = grid["cols"]
    row_v = grid["row_v"]

    if after_row is None:
        gaps = [row_v[r + 1] - row_v[r] for r in range(rows - 1)]
        after_row = int(np.argmax(gaps))
    after_row = max(0, min(after_row, rows - 2))

    split_ts = [float(grid["v_control_t"][after_row][c]) for c in range(cols)]
    cell_points = [
        _coons_cell_point(
            grid,
            after_row,
            c,
            0.5,
            0.5 * (split_ts[c] + split_ts[(c + 1) % cols]),
        )
        for c in range(cols)
    ]

    new_vertices: list[list[float]] = []
    upper_v_controls: list[list[float]] = []
    lower_v_controls: list[list[float]] = []

    for c in range(cols):
        p_top = grid["vertices"][after_row][c]
        v_apex = grid["v_controls"][after_row][c]
        p_bot = grid["vertices"][after_row + 1][c]
        s_t = split_ts[c]

        split_v = control_point_on_curve(p_top, v_apex, p_bot, s_t)
        up_ctrl = constrain_control(p_top, split_v, parabola_point(p_top, v_apex, p_bot, s_t - 1.0))
        low_ctrl = constrain_control(split_v, p_bot, parabola_point(p_top, v_apex, p_bot, s_t))

        new_vertices.append(split_v)
        upper_v_controls.append(up_ctrl)
        lower_v_controls.append(low_ctrl)

    new_h_controls = [
        constrain_control(new_vertices[c], new_vertices[(c + 1) % cols], cell_points[c])
        for c in range(cols)
    ]

    insert_idx = after_row + 1
    mean_t = float(np.mean(split_ts))
    grid["vertices"].insert(insert_idx, new_vertices)
    grid["h_controls"].insert(insert_idx, new_h_controls)
    grid["h_control_u"].insert(insert_idx, [0.5] * cols)
    grid["v_controls"][after_row] = upper_v_controls
    grid["v_controls"].insert(insert_idx, lower_v_controls)
    grid["v_control_t"][after_row] = [0.5] * cols
    grid["v_control_t"].insert(insert_idx, [0.5] * cols)
    grid["row_v"].insert(
        insert_idx, row_v[after_row] + mean_t * (row_v[after_row + 1] - row_v[after_row])
    )
    grid["row_manual"].insert(insert_idx, True)
    grid["rows"] = rows + 1
    return insert_idx


def remove_horizontal_line(grid: GridDict, row: int | None = None) -> bool:
    """Supprime une ligne brisée horizontale intermédiaire et fusionne les segments verticaux."""
    rows = grid["rows"]
    cols = grid["cols"]
    if rows <= MIN_HORIZONTAL_LINES:
        return False

    if row is None:
        manual_rows = [r for r in range(1, rows - 1) if grid["row_manual"][r]]
        row = manual_rows[-1] if manual_rows else rows - 2

    if not (0 < row < rows - 1):
        return False

    merged_v_controls: list[list[float]] = []
    merged_v_t: list[float] = []
    for c in range(cols):
        p_top = grid["vertices"][row - 1][c]
        p_bot = grid["vertices"][row + 1][c]
        mid_init = midpoint_2d(p_top, p_bot)
        apex, param_t, _ = _solve_control_from_target(
            p_top, p_bot, mid_init, 0.5, grid["vertices"][row][c], slide_only=False
        )
        merged_v_controls.append(apex)
        merged_v_t.append(param_t)

    grid["v_controls"][row - 1] = merged_v_controls
    grid["v_control_t"][row - 1] = merged_v_t
    del grid["v_controls"][row]
    del grid["v_control_t"][row]
    del grid["vertices"][row]
    del grid["h_controls"][row]
    del grid["h_control_u"][row]
    del grid["row_v"][row]
    del grid["row_manual"][row]
    grid["rows"] = rows - 1
    return True


def insert_vertical_line(grid: GridDict, after_col: int | None = None) -> int:
    """Insère une nouvelle ligne brisée verticale (rayon) au niveau des points bleu foncé."""
    rows = grid["rows"]
    cols = grid["cols"]
    col_u = grid["col_u"]

    if after_col is None:
        gaps = [
            (col_u[c + 1] if c + 1 < cols else 1.0) - col_u[c]
            for c in range(cols)
        ]
        after_col = int(np.argmax(gaps))
    after_col = max(0, min(after_col, cols - 1))
    next_col = (after_col + 1) % cols

    split_us = [float(grid["h_control_u"][r][after_col]) for r in range(rows)]
    cell_points = [
        _coons_cell_point(
            grid,
            r,
            after_col,
            0.5 * (split_us[r] + split_us[r + 1]),
            0.5,
        )
        for r in range(rows - 1)
    ]

    insert_idx = after_col + 1
    new_col_vertices: list[list[float]] = []

    for r in range(rows):
        p_left = grid["vertices"][r][after_col]
        h_apex = grid["h_controls"][r][after_col]
        p_right = grid["vertices"][r][next_col]
        s_u = split_us[r]

        split_v = control_point_on_curve(p_left, h_apex, p_right, s_u)
        left_ctrl = constrain_control(
            p_left, split_v, parabola_point(p_left, h_apex, p_right, s_u - 1.0)
        )
        right_ctrl = constrain_control(
            split_v, p_right, parabola_point(p_left, h_apex, p_right, s_u)
        )

        grid["vertices"][r].insert(insert_idx, split_v)
        grid["h_controls"][r][after_col] = left_ctrl
        grid["h_controls"][r].insert(insert_idx, right_ctrl)
        grid["h_control_u"][r][after_col] = 0.5
        grid["h_control_u"][r].insert(insert_idx, 0.5)
        new_col_vertices.append(split_v)

    for r in range(rows - 1):
        new_v_ctrl = constrain_control(
            new_col_vertices[r], new_col_vertices[r + 1], cell_points[r]
        )
        grid["v_controls"][r].insert(insert_idx, new_v_ctrl)
        grid["v_control_t"][r].insert(insert_idx, 0.5)

    u0 = col_u[after_col]
    u1 = col_u[after_col + 1] if after_col + 1 < cols else 1.0
    mean_u = float(np.mean(split_us))
    grid["col_u"].insert(insert_idx, u0 + mean_u * (u1 - u0))
    grid["col_manual"].insert(insert_idx, True)
    grid["cols"] = cols + 1
    return insert_idx


def remove_vertical_line(grid: GridDict, col: int | None = None) -> bool:
    """Supprime une ligne brisée verticale et fusionne les segments horizontaux adjacents."""
    rows = grid["rows"]
    cols = grid["cols"]
    if cols <= MIN_VERTICAL_LINES:
        return False

    if col is None:
        manual_cols = [c for c in range(1, cols) if grid["col_manual"][c]]
        col = manual_cols[-1] if manual_cols else cols - 1

    # On garde la colonne 0 (origine u=0 du panorama) intacte
    if not (0 < col < cols):
        return False

    prev_c = col - 1
    next_c = (col + 1) % cols

    for r in range(rows):
        p_left = grid["vertices"][r][prev_c]
        p_right = grid["vertices"][r][next_c]
        mid_init = midpoint_2d(p_left, p_right)
        apex, param_u, _ = _solve_control_from_target(
            p_left, p_right, mid_init, 0.5, grid["vertices"][r][col], slide_only=False
        )
        grid["h_controls"][r][prev_c] = apex
        grid["h_control_u"][r][prev_c] = param_u
        del grid["vertices"][r][col]
        del grid["h_controls"][r][col]
        del grid["h_control_u"][r][col]

    for r in range(rows - 1):
        del grid["v_controls"][r][col]
        del grid["v_control_t"][r][col]

    del grid["col_u"][col]
    del grid["col_manual"][col]
    grid["cols"] = cols - 1
    return True


def _reconstrain_adjacent_apexes(grid: GridDict, row: int, col: int) -> None:
    """Recontraint les sommets de courbure (apex) adjacents au sommet (row, col)."""
    rows = grid["rows"]
    cols = grid["cols"]
    for edge_c in ((col - 1) % cols, col):
        grid["h_controls"][row][edge_c] = constrain_control(
            grid["vertices"][row][edge_c],
            grid["vertices"][row][(edge_c + 1) % cols],
            grid["h_controls"][row][edge_c],
        )
    if row > 0:
        grid["v_controls"][row - 1][col] = constrain_control(
            grid["vertices"][row - 1][col],
            grid["vertices"][row][col],
            grid["v_controls"][row - 1][col],
        )
    if row < rows - 1:
        grid["v_controls"][row][col] = constrain_control(
            grid["vertices"][row][col],
            grid["vertices"][row + 1][col],
            grid["v_controls"][row][col],
        )


def drag_grid_point(
    grid: GridDict,
    kind: str,
    row: int,
    col: int,
    target_x: float,
    target_y: float,
    *,
    slide_only: bool = False,
) -> bool:
    """Déplace un point de la grille vers une position cible souris.

    Retourne True si la géométrie des courbes (et donc la LUT de rendu) a changé.
    """
    cols = grid["cols"]

    if kind == "vertex":
        grid["vertices"][row][col] = [float(target_x), float(target_y)]
        _reconstrain_adjacent_apexes(grid, row, col)
        return True

    if kind == "h_control":
        new_apex, new_u, changed = _solve_control_from_target(
            grid["vertices"][row][col],
            grid["vertices"][row][(col + 1) % cols],
            grid["h_controls"][row][col],
            grid["h_control_u"][row][col],
            (target_x, target_y),
            slide_only=slide_only,
        )
        grid["h_controls"][row][col] = new_apex
        grid["h_control_u"][row][col] = new_u
        return changed

    if kind == "v_control":
        new_apex, new_t, changed = _solve_control_from_target(
            grid["vertices"][row][col],
            grid["vertices"][row + 1][col],
            grid["v_controls"][row][col],
            grid["v_control_t"][row][col],
            (target_x, target_y),
            slide_only=slide_only,
        )
        grid["v_controls"][row][col] = new_apex
        grid["v_control_t"][row][col] = new_t
        return changed

    return False


def move_grid_point(
    grid: GridDict,
    kind: str,
    row: int,
    col: int,
    dx: float,
    dy: float,
) -> bool:
    """Déplace un sommet ou un point de contrôle par incrément (flèches directionnelles).

    Retourne True si la géométrie des courbes a été modifiée.
    """
    cols = grid["cols"]

    if kind == "vertex":
        vx, vy = grid["vertices"][row][col]
        grid["vertices"][row][col] = [vx + dx, vy + dy]
        _reconstrain_adjacent_apexes(grid, row, col)
        return True

    if kind == "h_control":
        new_apex, new_u, changed = _step_control_local(
            grid["vertices"][row][col],
            grid["vertices"][row][(col + 1) % cols],
            grid["h_controls"][row][col],
            grid["h_control_u"][row][col],
            dx,
            dy,
        )
        grid["h_controls"][row][col] = new_apex
        grid["h_control_u"][row][col] = new_u
        return changed

    if kind == "v_control":
        new_apex, new_t, changed = _step_control_local(
            grid["vertices"][row][col],
            grid["vertices"][row + 1][col],
            grid["v_controls"][row][col],
            grid["v_control_t"][row][col],
            dx,
            dy,
        )
        grid["v_controls"][row][col] = new_apex
        grid["v_control_t"][row][col] = new_t
        return changed

    return False


def get_grid_point(grid: GridDict, ref: PointRef) -> list[float] | None:
    """Retourne les coordonnées écran [x, y] du point référencé, ou None s'il n'existe plus."""
    kind, row, col = ref
    rows, cols = grid["rows"], grid["cols"]
    if kind == "vertex" and 0 <= row < rows and 0 <= col < cols:
        return grid["vertices"][row][col]
    if kind == "h_control" and 0 <= row < rows and 0 <= col < cols:
        return get_h_control_pos(grid, row, col)
    if kind == "v_control" and 0 <= row < rows - 1 and 0 <= col < cols:
        return get_v_control_pos(grid, row, col)
    return None


def find_grid_point_hit(
    grid: GridDict,
    mx: float,
    my: float,
    hit_radius: float,
    *,
    right_click_mode: bool = False,
) -> PointRef | None:
    """Retourne le point le plus proche sous le curseur : (kind, row, col)."""
    max_dist_sq = hit_radius ** 2
    rows = grid["rows"]
    cols = grid["cols"]

    if right_click_mode:
        hits: list[tuple[float, str, int, int]] = []
        for r in range(rows):
            for c in range(cols):
                hx, hy = get_h_control_pos(grid, r, c)
                d2 = (hx - mx) ** 2 + (hy - my) ** 2
                if d2 <= max_dist_sq:
                    hits.append((d2, "h_control", r, c))
                if grid["row_manual"][r] or (c > 0 and grid["col_manual"][c]):
                    vx, vy = grid["vertices"][r][c]
                    d2v = (vx - mx) ** 2 + (vy - my) ** 2
                    if d2v <= max_dist_sq:
                        hits.append((d2v, "vertex", r, c))
        for r in range(rows - 1):
            for c in range(cols):
                vx, vy = get_v_control_pos(grid, r, c)
                d2 = (vx - mx) ** 2 + (vy - my) ** 2
                if d2 <= max_dist_sq:
                    hits.append((d2, "v_control", r, c))
        if not hits:
            return None
        _, kind, r, c = min(hits)
        return (kind, r, c)

    # Clic gauche : priorité légère aux sommets pour éviter de rater une intersection
    vertex_hits: list[tuple[float, int, int]] = []
    for r in range(rows):
        for c in range(cols):
            vx, vy = grid["vertices"][r][c]
            d2 = (vx - mx) ** 2 + (vy - my) ** 2
            if d2 <= max_dist_sq:
                vertex_hits.append((d2, r, c))
    if vertex_hits:
        _, r, c = min(vertex_hits)
        return ("vertex", r, c)

    ctrl_hits: list[tuple[float, str, int, int]] = []
    for r in range(rows):
        for c in range(cols):
            hx, hy = get_h_control_pos(grid, r, c)
            d2 = (hx - mx) ** 2 + (hy - my) ** 2
            if d2 <= max_dist_sq:
                ctrl_hits.append((d2, "h_control", r, c))
    for r in range(rows - 1):
        for c in range(cols):
            vx, vy = get_v_control_pos(grid, r, c)
            d2 = (vx - mx) ** 2 + (vy - my) ** 2
            if d2 <= max_dist_sq:
                ctrl_hits.append((d2, "v_control", r, c))
    if ctrl_hits:
        _, kind, r, c = min(ctrl_hits)
        return (kind, r, c)

    return None
