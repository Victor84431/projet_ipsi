"""Calculs géométriques : paraboles de Lagrange, édition des contours et rééchantillonnage."""

from __future__ import annotations

from typing import Any

import numpy as np

Point2D = tuple[float, float]
ShapeDict = dict[str, Any]


def _parabola_point(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, t: float) -> Point2D:
    """Évalue la parabole passant par p0 (t=-1), p1 (t=0) et p2 (t=1)."""
    l_neg = (t * (t - 1.0)) / 2.0
    l_zero = -(t + 1.0) * (t - 1.0)
    l_pos = ((t + 1.0) * t) / 2.0

    x = float(p0[0] * l_neg + p1[0] * l_zero + p2[0] * l_pos)
    y = float(p0[1] * l_neg + p1[1] * l_zero + p2[1] * l_pos)
    return (x, y)


def parabola_point(p0, p1, p2, t: float) -> Point2D:
    """Point unique sur la parabole définie par 3 points pour le paramètre t."""
    pts = [np.asarray(pt, dtype=float) for pt in (p0, p1, p2)]
    return _parabola_point(pts[0], pts[1], pts[2], t)


def parabola_through_three(p0, p1, p2, samples: int = 80, strict: bool = False) -> list[Point2D]:
    """Échantillonne une parabole passant par 3 points."""
    limit = 1.0 if strict else 1.2
    ts = np.linspace(-limit, limit, samples)
    pts = [np.asarray(pt, dtype=float) for pt in (p0, p1, p2)]
    return [_parabola_point(pts[0], pts[1], pts[2], float(t)) for t in ts]


def constrain_control(start, end, point) -> list[float]:
    """Projette un point de contrôle sur la médiatrice du segment [start, end]."""
    start_arr = np.asarray(start, dtype=float)
    end_arr = np.asarray(end, dtype=float)
    point_arr = np.asarray(point, dtype=float)

    edge = end_arr - start_arr
    length = float(np.linalg.norm(edge))
    if length < 1e-6:
        return point_arr.tolist()

    perpendicular = np.array([-edge[1], edge[0]], dtype=float) / length
    midpoint = (start_arr + end_arr) / 2.0
    distance = float(np.dot(point_arr - midpoint, perpendicular))
    return (midpoint + perpendicular * distance).tolist()


def create_shape(corners, offsets) -> ShapeDict:
    """Construit une forme fermée à partir de sommets et d'offsets perpendiculaires."""
    vertices = [[float(p[0]), float(p[1])] for p in corners]
    controls: list[list[float]] = []

    for i, offset in enumerate(offsets):
        a = np.asarray(vertices[i], dtype=float)
        b = np.asarray(vertices[(i + 1) % len(vertices)], dtype=float)
        midpoint = (a + b) / 2.0
        edge = b - a
        perpendicular = np.array([-edge[1], edge[0]], dtype=float)
        norm = float(np.linalg.norm(perpendicular))
        if norm >= 1e-6:
            perpendicular /= norm
        else:
            perpendicular = np.array([0.0, 0.0], dtype=float)
        controls.append((midpoint + perpendicular * float(offset)).tolist())

    return {
        "vertices": vertices,
        "controls": controls,
        "manual_vertices": [False] * len(vertices),
    }


def create_default_shapes(width: int, height: int) -> tuple[ShapeDict, ShapeDict]:
    """Génère deux carrés concentriques par défaut adaptés à la résolution d'écran."""
    small_side = int(min(width, height) * 0.25)
    big_side = int(small_side * 1.8)
    cx, cy = width // 2, height // 2
    half_s = small_side // 2
    half_b = big_side // 2

    small_corners = [
        [cx - half_s, cy - half_s],
        [cx + half_s, cy - half_s],
        [cx + half_s, cy + half_s],
        [cx - half_s, cy + half_s],
    ]
    big_corners = [
        [cx - half_b, cy - half_b],
        [cx + half_b, cy - half_b],
        [cx + half_b, cy + half_b],
        [cx - half_b, cy + half_b],
    ]
    return create_shape(small_corners, [0.0] * 4), create_shape(big_corners, [0.0] * 4)


def normalize_loaded_shape(saved_shape: ShapeDict) -> ShapeDict:
    """Valide et normalise une forme chargée depuis le JSON (compatible v1 et v2)."""
    if "vertices" not in saved_shape:
        return create_shape(saved_shape["corners"], saved_shape["offsets"])

    vertices = [[float(p[0]), float(p[1])] for p in saved_shape["vertices"]]
    controls = [[float(p[0]), float(p[1])] for p in saved_shape["controls"]]
    manual_vertices = [bool(value) for value in saved_shape["manual_vertices"]]

    if len(vertices) < 3 or len(controls) != len(vertices) or len(manual_vertices) != len(vertices):
        raise ValueError(
            "Courbe sauvegardée invalide : vertices, controls et manual_vertices doivent avoir la même taille."
        )

    constrained_controls = [
        constrain_control(vertices[i], vertices[(i + 1) % len(vertices)], control)
        for i, control in enumerate(controls)
    ]
    return {
        "vertices": vertices,
        "controls": constrained_controls,
        "manual_vertices": manual_vertices,
    }


def split_curve_at_control(shape: ShapeDict, index: int) -> None:
    """Convertit un point de contrôle en sommet manuel et scinde le segment en deux."""
    vertices = shape["vertices"]
    controls = shape["controls"]

    start = vertices[index]
    control = controls[index]
    end = vertices[(index + 1) % len(vertices)]

    left_control = parabola_point(start, control, end, -0.5)
    right_control = parabola_point(start, control, end, 0.5)
    split_vertex = [float(control[0]), float(control[1])]

    left_control = constrain_control(start, split_vertex, left_control)
    right_control = constrain_control(split_vertex, end, right_control)

    vertices.insert(index + 1, split_vertex)
    shape["manual_vertices"].insert(index + 1, True)
    controls[index] = [float(left_control[0]), float(left_control[1])]
    controls.insert(index + 1, [float(right_control[0]), float(right_control[1])])


def merge_curve_at_manual_vertex(shape: ShapeDict, index: int) -> bool:
    """Supprime un sommet manuel et fusionne les deux segments adjacents."""
    vertices = shape["vertices"]
    controls = shape["controls"]
    if not shape["manual_vertices"][index]:
        return False

    previous_edge = (index - 1) % len(vertices)
    start = vertices[previous_edge]
    end = vertices[(index + 1) % len(vertices)]
    controls[previous_edge] = constrain_control(start, end, vertices[index])

    del vertices[index]
    del controls[index]
    del shape["manual_vertices"][index]
    return True


def move_shape_point(shape: ShapeDict, kind: str, index: int, dx: float, dy: float) -> None:
    """Déplace un sommet ou un point de contrôle tout en maintenant les contraintes."""
    if kind == "vertex":
        vertex = shape["vertices"][index]
        shape["vertices"][index] = [vertex[0] + dx, vertex[1] + dy]
        vertex_count = len(shape["vertices"])
        for edge_index in {(index - 1) % vertex_count, index}:
            shape["controls"][edge_index] = constrain_control(
                shape["vertices"][edge_index],
                shape["vertices"][(edge_index + 1) % vertex_count],
                shape["controls"][edge_index],
            )
        return

    start = shape["vertices"][index]
    end = shape["vertices"][(index + 1) % len(shape["vertices"])]
    control = shape["controls"][index]
    shape["controls"][index] = constrain_control(
        start, end, [control[0] + dx, control[1] + dy]
    )


def sample_shape(shape: ShapeDict, samples_per_curve: int, strict: bool = False) -> list[Point2D]:
    """Échantillonne l'ensemble de la boucle fermée d'une forme."""
    vertices = shape["vertices"]
    controls = shape["controls"]
    loop: list[Point2D] = []
    vertex_count = len(vertices)

    for i, control in enumerate(controls):
        curve = parabola_through_three(
            vertices[i],
            control,
            vertices[(i + 1) % vertex_count],
            samples=samples_per_curve,
            strict=strict,
        )
        loop.extend(curve[:-1])
    return loop


def resample_closed_loop(points: list[Point2D], sample_count: int) -> list[Point2D]:
    """Rééchantillonne uniformément par abscisse curviligne une courbe fermée."""
    pts = np.asarray(points, dtype=float)
    lengths = np.linalg.norm(np.roll(pts, -1, axis=0) - pts, axis=1)
    cumulative = np.concatenate(([0.0], np.cumsum(lengths)))
    if cumulative[-1] <= 1e-9:
        return [(float(pts[0, 0]), float(pts[0, 1]))] * sample_count

    distances = np.linspace(0.0, cumulative[-1], sample_count, endpoint=False)
    xs = np.interp(distances, cumulative, np.append(pts[:, 0], pts[0, 0]))
    ys = np.interp(distances, cumulative, np.append(pts[:, 1], pts[0, 1]))
    return list(zip(xs.tolist(), ys.tolist()))


def find_point_hit(
    shapes: dict[str, ShapeDict],
    mx: float,
    my: float,
    hit_radius: float,
    *,
    right_click_mode: bool = False,
) -> tuple[str, str, int] | None:
    """Retourne le point le plus proche sous le curseur : (shape_name, kind, index)."""
    max_dist_sq = hit_radius ** 2

    if right_click_mode:
        hits: list[tuple[float, str, str, int]] = []
        for name, shape in shapes.items():
            for i, point in enumerate(shape["controls"]):
                dist_sq = (point[0] - mx) ** 2 + (point[1] - my) ** 2
                if dist_sq <= max_dist_sq:
                    hits.append((dist_sq, name, "control", i))
            for i, point in enumerate(shape["vertices"]):
                if not shape["manual_vertices"][i]:
                    continue
                dist_sq = (point[0] - mx) ** 2 + (point[1] - my) ** 2
                if dist_sq <= max_dist_sq:
                    hits.append((dist_sq, name, "vertex", i))
        if not hits:
            return None
        _, name, kind, idx = min(hits)
        return (name, kind, idx)

    for name, shape in shapes.items():
        for i, point in enumerate(shape["vertices"]):
            if (point[0] - mx) ** 2 + (point[1] - my) ** 2 <= max_dist_sq:
                return (name, "vertex", i)
        for i, point in enumerate(shape["controls"]):
            if (point[0] - mx) ** 2 + (point[1] - my) ** 2 <= max_dist_sq:
                return (name, "control", i)

    return None
