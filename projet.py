# type: ignore
# Third fix: ensure c has same shape as a by broadcasting explicitly.
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

def normalize(v, eps=1e-9):
    norm = np.linalg.norm(v, axis=-1, keepdims=True)
    norm = np.maximum(norm, eps)
    return v / norm

def clamp(x, a=-1.0, b=1.0):
    return np.minimum(np.maximum(x, a), b)

def calculate_theta_min_max_grid(X, Y, Z, longueur, largeur, hauteur):
    """
    Calcule l'angle minimum et maximum pour chaque point de la grille d'émission du projecteur.
    theta_min : angle vers les coins du plafond (plus proches du miroir) = angles plus petits
    theta_max : angle vers les coins du sol (plus éloignés du miroir) = angles plus grands
    """
    # Le miroir est au plafond (z=0), le projecteur est au sol (z=hauteur)
    projector_z = hauteur
    
    # Points de référence pour theta_min : coins du plafond (angles plus petits)
    coins_plafond = np.array([
        [-longueur/2, -largeur/2, 0],  # coin plafond bas-gauche
        [longueur/2, -largeur/2, 0],   # coin plafond bas-droite  
        [-longueur/2, largeur/2, 0],   # coin plafond haut-gauche
        [longueur/2, largeur/2, 0]     # coin plafond haut-droite
    ])
    
    # Points de référence pour theta_max : coins du sol (angles plus grands)
    coins_sol = np.array([
        [-longueur/2, -largeur/2, hauteur],  # coin sol bas-gauche²
        [longueur/2, -largeur/2, hauteur],   # coin sol bas-droite  
        [-longueur/2, largeur/2, hauteur],   # coin sol haut-gauche
        [longueur/2, largeur/2, hauteur]     # coin sol haut-droite
    ])
    
    h, w = X.shape
    theta_min_grid = np.full((h, w), 180.0, dtype=float)  # Commencer par un grand angle
    theta_max_grid = np.full((h, w), 0.0, dtype=float)    # Commencer par un petit angle
    
    # Direction principale : du projecteur vers le centre du miroir
    vec_to_mirror = np.array([0, 0, -hauteur])  # de z=hauteur vers z=0
    vec_to_mirror_norm = normalize(vec_to_mirror.reshape(1, -1)).flatten()
    
    for i in range(h):
        if i % 20 == 0:  # Affichage moins fréquent
            print(f"Calcul theta_min/max - ligne {i}/{h} ({(i/h)*100:.1f}%)")
        for j in range(w):
            # Position de ce point d'émission du projecteur
            emit_point = np.array([X[i, j], Y[i, j], projector_z])
            
            # Calculer theta_min : angle minimal vers les coins du plafond
            for coin in coins_plafond:
                vec_to_coin = coin - emit_point
                vec_to_coin_norm = normalize(vec_to_coin.reshape(1, -1)).flatten()
                dot = np.sum(vec_to_coin_norm * vec_to_mirror_norm)
                dot = clamp(dot, -1.0, 1.0)
                angle = np.degrees(np.arccos(dot))
                theta_min_grid[i, j] = min(theta_min_grid[i, j], angle)
            
            # Calculer theta_max : angle maximal vers les coins du sol
            for coin in coins_sol:
                vec_to_coin = coin - emit_point
                vec_to_coin_norm = normalize(vec_to_coin.reshape(1, -1)).flatten()
                dot = np.sum(vec_to_coin_norm * vec_to_mirror_norm)
                dot = clamp(dot, -1.0, 1.0)
                angle = np.degrees(np.arccos(dot))
                theta_max_grid[i, j] = max(theta_max_grid[i, j], angle)
    
    # Retourner les valeurs calculées physiquement sans forçage arbitraire.
    # REMARQUE : précédemment on appliquait un clamp à 120° (heuristique) —
    # cela masquait la valeur réelle de theta_max. Pour la vérité physique,
    # on renvoie les angles tels qu'ils sont calculés à partir des coins.
    return theta_min_grid, theta_max_grid

def calculate_wall_intersections(P, Rref, longueur, largeur, hauteur):
    """
    Calcule où les rayons réfléchis touchent les murs de la salle.
    P: points sur le miroir
    Rref: directions des rayons réfléchis
    longueur, largeur, hauteur: dimensions de la salle
    """
    h, w, _ = P.shape
    wall_positions = np.full((h, w, 3), np.nan, dtype=float)
    wall_types = np.full((h, w), -1, dtype=int)  # -1=pas d'intersection, 0=sol, 1=plafond, 2=mur_x, 3=mur_y
    
    # Définir les plans des murs
    # Sol: z = hauteur, Plafond: z = 0
    # Murs X: x = ±longueur/2, Murs Y: y = ±largeur/2
    
    for i in range(h):
        for j in range(w):
            if np.any(np.isnan(P[i, j])) or np.any(np.isnan(Rref[i, j])):
                continue
                
            point = P[i, j]
            direction = Rref[i, j]
            
            min_t = float('inf')
            intersection_point = None
            wall_type = -1
            
            # Éviter les directions nulles
            if np.linalg.norm(direction) < 1e-6:
                continue
            
            # Test intersection avec le sol (z = hauteur)
            if abs(direction[2]) > 1e-6:
                t = (hauteur - point[2]) / direction[2]
                if t > 1e-6 and t < min_t:  # t > 0 pour aller vers l'avant
                    hit_point = point + t * direction
                    if (abs(hit_point[0]) <= longueur/2 and abs(hit_point[1]) <= largeur/2):
                        min_t = t
                        intersection_point = hit_point
                        wall_type = 0  # sol
            
            # Test intersection avec le plafond (z = 0) - exclu car c'est là où est le miroir
            # On peut l'ajouter si besoin
            
            # Test intersection avec murs X (x = ±longueur/2)
            if abs(direction[0]) > 1e-6:
                for wall_x in [-longueur/2, longueur/2]:
                    t = (wall_x - point[0]) / direction[0]
                    if t > 1e-6 and t < min_t:
                        hit_point = point + t * direction
                        if (0 <= hit_point[2] <= hauteur and abs(hit_point[1]) <= largeur/2):
                            min_t = t
                            intersection_point = hit_point
                            wall_type = 2  # mur X
            
            # Test intersection avec murs Y (y = ±largeur/2)
            if abs(direction[1]) > 1e-6:
                for wall_y in [-largeur/2, largeur/2]:
                    t = (wall_y - point[1]) / direction[1]
                    if t > 1e-6 and t < min_t:
                        hit_point = point + t * direction
                        if (0 <= hit_point[2] <= hauteur and abs(hit_point[0]) <= longueur/2):
                            min_t = t
                            intersection_point = hit_point
                            wall_type = 3  # mur Y
            
            if intersection_point is not None:
                wall_positions[i, j] = intersection_point
                wall_types[i, j] = wall_type
    
    return wall_positions, wall_types

def create_image_mapping(wall_positions, wall_types, longueur, largeur, hauteur, target_width=1920, target_height=1080):
    """
    Crée une correspondance entre l'image donut et une image rectangulaire.
    """
    h, w, _ = wall_positions.shape

    # Coordonnées UV initialisées
    uv_coordinates = np.full((h, w, 2), np.nan, dtype=float)

    # On va normaliser séparément par type de surface en utilisant l'étendue réelle
    # Cela évite de n'utiliser qu'une portion (bas ou haut) de l'image source.
    for wall_type in [0, 2, 3]:
        mask = (wall_types == wall_type)
        if not np.any(mask):
            continue

        pts = wall_positions[mask]  # (N,3)

        if wall_type == 0:
            # Sol : u <- x, v <- y (vue du dessus)
            xs = pts[:, 0]
            ys = pts[:, 1]
            # utiliser l'étendue réelle pour normaliser
            x_min, x_max = xs.min(), xs.max()
            y_min, y_max = ys.min(), ys.max()
            # si étendue nulle, retomber sur la géométrie de la salle
            if abs(x_max - x_min) < 1e-6:
                x_min, x_max = -longueur/2, longueur/2
            if abs(y_max - y_min) < 1e-6:
                y_min, y_max = -largeur/2, largeur/2

            # normaliser et écrire
            u = (xs - x_min) / (x_max - x_min)
            v = (ys - y_min) / (y_max - y_min)

        elif wall_type == 2:
            # Mur X (x = ±longueur/2) : u <- y, v <- hauteur (z)
            ys = pts[:, 1]
            zs = pts[:, 2]
            y_min, y_max = ys.min(), ys.max()
            z_min, z_max = zs.min(), zs.max()
            if abs(y_max - y_min) < 1e-6:
                y_min, y_max = -largeur/2, largeur/2
            if abs(z_max - z_min) < 1e-6:
                z_min, z_max = 0.0, hauteur

            u = (ys - y_min) / (y_max - y_min)
            # inverser pour que v=0 -> haut, v=1 -> bas
            v = 1.0 - (zs - z_min) / (z_max - z_min)

        else:  # wall_type == 3 (Mur Y)
            # Mur Y (y = ±largeur/2) : u <- x, v <- hauteur (z)
            xs = pts[:, 0]
            zs = pts[:, 2]
            x_min, x_max = xs.min(), xs.max()
            z_min, z_max = zs.min(), zs.max()
            if abs(x_max - x_min) < 1e-6:
                x_min, x_max = -longueur/2, longueur/2
            if abs(z_max - z_min) < 1e-6:
                z_min, z_max = 0.0, hauteur

            u = (xs - x_min) / (x_max - x_min)
            v = 1.0 - (zs - z_min) / (z_max - z_min)

        # Convertir u,v en pixels source
        pixel_x = np.clip((u * (target_width - 1)), 0, target_width - 1)
        pixel_y = np.clip((v * (target_height - 1)), 0, target_height - 1)

        # Écrire dans la grille UV (en retrouvant les indices)
        idxs = np.where(mask)
        uv_coordinates[idxs] = np.stack([pixel_x, pixel_y], axis=-1)

    return uv_coordinates

def create_grid_and_mask(C, R, O, z_plane,
                         x_range, y_range, w, h,
                         light_point=None, directional=False, L_dir=None,
                         projector_grid=None, projector_direction=None,
                         longueur=None, largeur=None, hauteur=None,
                         projection='pinhole'):

    xs = np.linspace(x_range[0], x_range[1], w)
    ys = np.linspace(y_range[1], y_range[0], h)
    X, Y = np.meshgrid(xs, ys)
    Z = np.full_like(X, z_plane, dtype=float)

    if projection == 'pinhole':
        pts_on_plane = np.stack([X, Y, Z], axis=-1)  # (h,w,3)
        O_arr = np.array(O, dtype=float).reshape((1,1,3))
        D = pts_on_plane - O_arr
        D = normalize(D)
        O_minus_C = O_arr - np.array(C, dtype=float).reshape((1,1,3))
    elif projection == 'orthographic':
        pts_on_plane = np.stack([X, Y, Z], axis=-1)
        D = np.broadcast_to(np.array(O, dtype=float).reshape((1,1,3)), pts_on_plane.shape)
        D = normalize(D)
        O_arr = pts_on_plane
        O_minus_C = O_arr - np.array(C, dtype=float).reshape((1,1,3))
    else:
        raise ValueError("projection must be 'pinhole' or 'orthographic'")

    a = np.sum(D * D, axis=-1)
    b = 2.0 * np.sum(D * O_minus_C, axis=-1)

    # ensure c has same shape as a (broadcast if needed)
    c_raw = np.sum(O_minus_C * O_minus_C, axis=-1) - R*R  # may be (1,1) or (h,w)
    c = np.broadcast_to(c_raw, a.shape)

    disc = b*b - 4*a*c
    intersect_mask = disc >= 0

    h_w = h * w
    P = np.zeros((h_w, 3), dtype=float)
    N = np.zeros_like(P)
    Rref = np.zeros_like(P)
    angle_deg = np.full((h_w,), 180.0, dtype=float)

    D_flat = D.reshape((h_w, 3))
    if projection == 'pinhole':
        O_flat = np.tile(np.array(O, dtype=float).reshape((1,3)), (h_w,1))
    else:
        O_flat = O_arr.reshape((h_w,3))

    a_flat = a.ravel()
    b_flat = b.ravel()
    c_flat = c.ravel()
    disc_flat = disc.ravel()
    intersect_flat = intersect_mask.ravel()

    idx = np.where(intersect_flat)[0]
    if idx.size > 0:
        a_vals = a_flat[idx]
        b_vals = b_flat[idx]
        c_vals = c_flat[idx]
        disc_vals = disc_flat[idx]

        sqrt_disc = np.sqrt(disc_vals)
        t1 = (-b_vals - sqrt_disc) / (2*a_vals)
        t2 = (-b_vals + sqrt_disc) / (2*a_vals)
        t = np.where(t1 > 1e-6, t1, np.where(t2 > 1e-6, t2, np.inf))

        D_sel = D_flat[idx]
        O_sel = O_flat[idx]
        P_sel = O_sel + (t[:,None] * D_sel)
        P[idx] = P_sel

        C_arr = np.array(C, dtype=float).reshape((1,3))
        N_sel = P_sel - C_arr
        N_sel = normalize(N_sel)
        N[idx] = N_sel

        if directional or projector_grid is not None:
            # Rayons parallèles depuis un projecteur
            if projector_direction is not None:
                # Direction spécifiée pour le projecteur
                L_sel = np.broadcast_to(np.array(projector_direction, dtype=float).reshape((1,3)), P_sel.shape)
                L_sel = normalize(L_sel)
            elif L_dir is not None:
                # Direction par défaut
                L_sel = np.broadcast_to(np.array(L_dir, dtype=float).reshape((1,3)), P_sel.shape)
                L_sel = normalize(L_sel)
            else:
                raise ValueError("projector mode requires projector_direction or L_dir")
        else:
            # Source ponctuelle (ancien comportement)
            if light_point is None:
                raise ValueError("point light requested but light_point is None")
            S_arr = np.array(light_point, dtype=float).reshape((1,3))
            L_sel = P_sel - S_arr
            L_sel = normalize(L_sel)

        LdotN = np.sum(L_sel * N_sel, axis=-1, keepdims=True)
        R_sel = L_sel - 2.0 * LdotN * N_sel
        R_sel = normalize(R_sel)
        Rref[idx] = R_sel

        V_sel = np.array(O, dtype=float).reshape((1,3)) - P_sel
        V_sel = normalize(V_sel)

        dotRV = np.sum(R_sel * V_sel, axis=-1)
        dotRV = clamp(dotRV, -1.0, 1.0)
        ang = np.degrees(np.arccos(dotRV))
        angle_deg[idx] = ang

    P = P.reshape((h, w, 3))
    N = N.reshape((h, w, 3))
    Rref = Rref.reshape((h, w, 3))
    angle_deg = angle_deg.reshape((h, w))

    # Calculer theta_min et theta_max pour chaque point de la grille si projecteur
    if projector_grid and longueur is not None and largeur is not None and hauteur is not None:
        # Créer une grille d'émission du projecteur
        projector_x = np.linspace(x_range[0], x_range[1], w)
        projector_y = np.linspace(y_range[1], y_range[0], h)
        proj_X, proj_Y = np.meshgrid(projector_x, projector_y)
        
        # Calculer theta_min et theta_max pour chaque point de la grille
        theta_min_grid, theta_max_grid = calculate_theta_min_max_grid(proj_X, proj_Y, None, longueur, largeur, hauteur)
        print(f"Theta_min grille - min: {np.min(theta_min_grid):.2f}°, max: {np.max(theta_min_grid):.2f}°")
        print(f"Theta_max grille - min: {np.min(theta_max_grid):.2f}°, max: {np.max(theta_max_grid):.2f}°")

        # --- Vérification : calculer explicitement les angles vers coins plafond (top) et sol (bottom)
        # et vérifier l'affectation theta_min / theta_max
        projector_z = hauteur
        h_g, w_g = proj_X.shape
        # vecteur de référence (vers le miroir centre)
        vec_to_mirror = np.array([0.0, 0.0, -hauteur])
        vec_to_mirror_norm = normalize(vec_to_mirror.reshape(1, -1)).flatten()

        # coins plafond (top) et coins sol (bottom)
        coins_plafond = np.array([
            [-longueur/2, -largeur/2, 0],
            [longueur/2, -largeur/2, 0],
            [-longueur/2, largeur/2, 0],
            [longueur/2, largeur/2, 0]
        ])
        coins_sol = np.array([
            [-longueur/2, -largeur/2, hauteur],
            [longueur/2, -largeur/2, hauteur],
            [-longueur/2, largeur/2, hauteur],
            [longueur/2, largeur/2, hauteur]
        ])

        # calcul vectorisé des angles
        angles_ceiling = np.full((h_g, w_g, 4), np.nan)
        angles_floor = np.full((h_g, w_g, 4), np.nan)
        for k, coin in enumerate(coins_plafond):
            vec = coin - np.stack([proj_X, proj_Y, np.full_like(proj_X, projector_z)], axis=-1)
            vecn = normalize(vec.reshape(-1,3)).reshape((h_g, w_g, 3))
            dots = np.sum(vecn * vec_to_mirror_norm, axis=-1)
            dots = clamp(dots, -1.0, 1.0)
            angles_ceiling[:,:,k] = np.degrees(np.arccos(dots))
        for k, coin in enumerate(coins_sol):
            vec = coin - np.stack([proj_X, proj_Y, np.full_like(proj_X, projector_z)], axis=-1)
            vecn = normalize(vec.reshape(-1,3)).reshape((h_g, w_g, 3))
            dots = np.sum(vecn * vec_to_mirror_norm, axis=-1)
            dots = clamp(dots, -1.0, 1.0)
            angles_floor[:,:,k] = np.degrees(np.arccos(dots))

        # définir angle top = min over ceiling corners (plus petit angle vers le haut)
        angle_top_min = np.min(angles_ceiling, axis=-1)
        # definir angle bottom = max over floor corners (plus grand angle vers le bas)
        angle_bottom_max = np.max(angles_floor, axis=-1)

        tol = 1e-3
        match_min_top = np.sum(np.abs(theta_min_grid - angle_top_min) < tol)
        match_min_bottom = np.sum(np.abs(theta_min_grid - angle_bottom_max) < tol)
        match_max_top = np.sum(np.abs(theta_max_grid - angle_top_min) < tol)
        match_max_bottom = np.sum(np.abs(theta_max_grid - angle_bottom_max) < tol)

        print("\nVérification des définitions :")
        print(f"  theta_min == angle_top (ceiling-min) : {match_min_top} cellules")
        print(f"  theta_min == angle_bottom (floor-max) : {match_min_bottom} cellules")
        print(f"  theta_max == angle_top (ceiling-min) : {match_max_top} cellules")
        print(f"  theta_max == angle_bottom (floor-max) : {match_max_bottom} cellules")
        print("(idéalement theta_min == angle_top et theta_max == angle_bottom)")
        
        # Utiliser les grilles de theta_min et theta_max pour le filtrage angulaire
        angle_filtered_mask = (angle_deg >= theta_min_grid) & (angle_deg <= theta_max_grid) & intersect_mask
        
        # Calculer les intersections avec les murs pour la correspondance d'image
        print("Calcul des intersections avec les murs...")
        wall_positions, wall_types = calculate_wall_intersections(P, Rref, longueur, largeur, hauteur)
        
        # IMPORTANT: Le masque de projection final = seulement les pixels qui touchent les murs
        # Exclure explicitement le sol (wall_type == 0) si on ne veut pas projeter dessus
        wall_hit_mask = (wall_types >= 0) & (wall_types != 0)  # Pixels qui touchent un mur (sans le sol)
        filtered_mask = angle_filtered_mask & wall_hit_mask  # Combiner filtre angulaire + intersection murs

        # Si le filtrage angulaire élimine toutes les intersections murales,
        # cela signifie que la fenêtre angulaire est trop stricte pour couvrir
        # les rayons réellement réfléchis vers les murs. Dans ce cas on tombe
        # en fallback pragmatique : garder tous les pixels qui touchent les murs
        # (ignorer le filtre angulaire) afin d'obtenir une correspondance utile.
        if np.sum(filtered_mask) == 0 and np.sum(wall_hit_mask) > 0:
            print("Warning: angular filter removed all wall intersections — falling back to geometric wall hits (no angular filter).")
            filtered_mask = wall_hit_mask.copy()

        # Limiter les intersections aux pixels du masque de projection final
        wall_types_filtered = wall_types.copy()
        wall_types_filtered[~filtered_mask] = -1  # Supprimer les intersections en dehors du masque

        wall_positions_filtered = wall_positions.copy()
        wall_positions_filtered[~filtered_mask] = np.nan  # Supprimer les positions en dehors du masque

        # Créer la correspondance d'image SEULEMENT pour les pixels filtrés
        print("Création de la correspondance d'image...")
        uv_mapping = create_image_mapping(wall_positions_filtered, wall_types_filtered, longueur, largeur, hauteur)

        # Statistiques sur les intersections FILTRÉES
        total_angle_filtered = np.sum(angle_filtered_mask)
        valid_intersections = np.sum(wall_types_filtered >= 0)
        sol_hits = np.sum(wall_types_filtered == 0)
        mur_x_hits = np.sum(wall_types_filtered == 2)
        mur_y_hits = np.sum(wall_types_filtered == 3)

        print(f"Pixels avec bon angle (theta_min/max): {total_angle_filtered} pixels")
        print(f"Intersections avec les murs (filtrées): {valid_intersections} pixels")
        print(f"  - Sol: {sol_hits} pixels")
        print(f"  - Murs X: {mur_x_hits} pixels")
        print(f"  - Murs Y: {mur_y_hits} pixels")

        # Le masque final = seulement les pixels utiles (qui touchent les murs)
        total_mask_pixels = np.sum(filtered_mask)
        print(f"  - Masque de projection final (utile): {total_mask_pixels} pixels")
        print(f"  - Rayons perdus (angle OK mais pas de mur): {total_angle_filtered - total_mask_pixels} pixels")

        return dict(intersect_mask=intersect_mask, P=P, N=N, Rref=Rref, angle_deg=angle_deg, filtered_mask=filtered_mask,
                    X=X, Y=Y, theta_min_grid=theta_min_grid, theta_max_grid=theta_max_grid,
                    wall_positions=wall_positions_filtered, wall_types=wall_types_filtered, uv_mapping=uv_mapping)
    else:
        # Mode classique avec theta_min global
        theta_min = 45  # valeur par défaut
        theta_max = 90
        filtered_mask = (angle_deg >= float(theta_min)) & (angle_deg <= float(theta_max)) & intersect_mask
        
        return dict(intersect_mask=intersect_mask, P=P, N=N, Rref=Rref, angle_deg=angle_deg, filtered_mask=filtered_mask,
                    X=X, Y=Y, theta_min=theta_min, theta_max=theta_max)

# Run the example
if __name__ == "__main__":
    C = (0.0, 0.0, 0.0)  # Centre du miroir sphérique
    R = 0.3  # Rayon du miroir
    O = (0.0, 0.0, -2.7)  # Position de l'observateur
    z_plane = -2.0  # Plan de projection
    w, h = 1920, 1080  # Résolution

    facteur_precision_vitesse = 0.20

    w = int(w * facteur_precision_vitesse)
    h = int(h * facteur_precision_vitesse)

    # Calculer les ranges en fonction du rayon du miroir
    # Le cercle de projection doit être plus petit que le miroir
    projection_factor = 0.9
    max_projection_radius = R * projection_factor
    
    # Maintenir le ratio 16:9
    aspect_ratio = 16/9
    wp = max_projection_radius / aspect_ratio * 0.5  # largeur
    hp = max_projection_radius * 0.5                 # hauteur

    x_range = (-wp, wp)  # Zone à analyser en X
    y_range = (-hp, hp)  # Zone à analyser en Y
    
    print(f"Projection - Largeur: {wp*2:.3f}m, Hauteur: {hp*2:.3f}m")
    print(f"Rayon miroir: {R}m, Rayon projection: {max_projection_radius:.3f}m")

    # Configuration du projecteur (rayons parallèles)
    projector_direction = (0.0, 0.0, -1.0)  # Direction des rayons (vers le haut, vers le miroir au plafond)
    projector_grid = True  # Active le mode projecteur
    
    # Dimensions de la salle
    longueur = 1.46#3.78  # tableau
    largeur = 1.32#2.66   # fenetre
    hauteur = 2.7    # hauteur du miroir

    data = create_grid_and_mask(C, R, O, z_plane,
                                x_range, y_range, w, h,
                                directional=True,  # Active les rayons parallèles
                                projector_grid=projector_grid,
                                projector_direction=projector_direction,
                                longueur=longueur, largeur=largeur, hauteur=hauteur,
                                projection='pinhole')

    mask = data['filtered_mask']
    angle = data['angle_deg']
    
    # Visualisation de la correspondance d'image si disponible
    if 'uv_mapping' in data:
        uv_mapping = data['uv_mapping']
        wall_types = data['wall_types']
        
        # Créer une image de correspondance colorée selon le type de mur
        correspondence_image = np.zeros((h, w, 3), dtype=float)
        
        # Couleurs pour chaque type de surface (plus de gris car plus de pixels sans mur dans le masque)
        colors = {
            0: [1.0, 0.0, 0.0],  # Sol = Rouge
            2: [0.0, 1.0, 0.0],  # Mur X = Vert  
            3: [0.0, 0.0, 1.0],  # Mur Y = Bleu
        }
        
        # Appliquer les couleurs aux pixels du masque de projection
        for wall_type, color in colors.items():
            mask_type = (wall_types == wall_type)
            correspondence_image[mask_type] = color
        
        # Afficher la correspondance
        plt.figure(figsize=(12, 8))
        
        plt.subplot(2, 3, 1)
        plt.title("Masque de projection\n(seulement pixels touchant les murs)")
        plt.imshow(mask.astype(float), origin='upper', cmap='gray')
        
        plt.subplot(2, 3, 2)
        plt.title("Types de surfaces\n(Rouge=Sol, Vert=MurX, Bleu=MurY)")
        plt.imshow(correspondence_image, origin='upper')
        
        plt.subplot(2, 3, 3)
        plt.title("Angles de réflexion")
        im = plt.imshow(angle, origin='upper')
        plt.colorbar(im, label='degrees')
        
        # Visualiser les coordonnées UV pour chaque surface
        for i, (wall_type, color, name) in enumerate([(0, 'Reds', 'Sol'), (2, 'Greens', 'Mur X'), (3, 'Blues', 'Mur Y')]):
            plt.subplot(2, 3, 4 + i)
            uv_surface = uv_mapping.copy()
            uv_surface[wall_types != wall_type] = np.nan
            
            if np.any(~np.isnan(uv_surface)):
                plt.title(f"Coordonnées UV - {name}")
                im = plt.imshow(uv_surface[:,:,0], origin='upper', cmap=color)
                plt.colorbar(im, label='Pixel X dans image source')
            else:
                plt.title(f"Pas de {name}")
                plt.text(0.5, 0.5, f"Aucune intersection\navec {name}", 
                        ha='center', va='center', transform=plt.gca().transAxes)
        
        plt.tight_layout()

        
        # Sauvegarder la correspondance pour utilisation ultérieure
        print(f"\nCorrespondance UV calculée:")
        print(f"Shape: {uv_mapping.shape}")
        valid_uv = ~np.isnan(uv_mapping[:,:,0])
        print(f"Pixels avec correspondance valide: {np.sum(valid_uv)}")
    
    # Gérer l'affichage selon le mode (grille ou global)
    if 'theta_min_grid' in data and 'theta_max_grid' in data:
        theta_min_grid = data['theta_min_grid']
        theta_max_grid = data['theta_max_grid']
        title = f"Filtered pixels with variable theta_min/max (white = kept)"
        print(f"Theta_min range: [{np.min(theta_min_grid):.1f}, {np.max(theta_min_grid):.1f}]°")
        print(f"Theta_max range: [{np.min(theta_max_grid):.1f}, {np.max(theta_max_grid):.1f}]°")
    elif 'theta_min_grid' in data:
        theta_min_grid = data['theta_min_grid']
        theta_max_used = data['theta_max']
        title = f"Filtered pixels with variable theta_min (white = kept)"
        print(f"Theta_min range: [{np.min(theta_min_grid):.1f}, {np.max(theta_min_grid):.1f}]°")
    else:
        theta_min_used = data['theta_min']
        theta_max_used = data['theta_max']
        title = f"Filtered pixels where angle in [{theta_min_used:.1f},{theta_max_used}] deg (white = kept)"

    plt.figure(figsize=(6,4))
    plt.title(title)
    plt.imshow(mask.astype(float), origin='upper')
    plt.xlabel('pixel x')
    plt.ylabel('pixel y')
    plt.tight_layout()


    plt.figure(figsize=(6,4))
    plt.title("Angle between reflected vector and view (degrees)")
    im = plt.imshow(angle, origin='upper')
    plt.colorbar(im, label='degrees')
    plt.xlabel('pixel x')
    plt.ylabel('pixel y')
    plt.tight_layout()


    print("Kept pixels:", np.sum(mask), "/", mask.size)

    # Enregistrer la correspondance UV pour diagnostics
    uv_out_path = r".\uv_mapping.npy"
    try:
        np.save(uv_out_path, uv_mapping)
        print(f"Saved UV mapping to: {uv_out_path}")
    except Exception as e:
        print(f"Warning: failed to save uv_mapping: {e}")

    # Calculer la couverture par ligne (source row) pour diagnostiquer quelle partie
    # de l'image source est effectivement utilisée par le donut.
    try:
        valid_idx = ~np.isnan(uv_mapping[:,:,1])
        if np.any(valid_idx):
            src_h = 1080
            # arrondir les coordonnées py en entiers
            py_vals = uv_mapping[:,:,1][valid_idx]
            py_int = np.clip(np.floor(py_vals).astype(int), 0, src_h-1)
            coverage = np.bincount(py_int, minlength=src_h)
            # Sauver coverage en image (vertical bar)
            import matplotlib
            matplotlib.use('Agg')
            import matplotlib.pyplot as plt
            plt.figure(figsize=(4,6))
            plt.plot(coverage, np.arange(src_h))
            plt.gca().invert_yaxis()
            plt.xlabel('count')
            plt.ylabel('source row (y)')
            plt.title('Coverage per source row')
            cov_path = r"./donut_coverage_per_row.png"
            plt.savefig(cov_path, bbox_inches='tight')
            plt.close()
            print(f"Saved coverage image to: {cov_path}")
            # Print some quick stats
            nonzero_rows = np.where(coverage > 0)[0]
            if nonzero_rows.size > 0:
                print(f"Source rows used: {nonzero_rows.min()} .. {nonzero_rows.max()} (count rows {nonzero_rows.size})")
            else:
                print("No source rows used (unexpected)")
    except Exception as e:
        print(f"Warning: coverage diagnostic failed: {e}")

    # Pour mapper une image source vers l'image donut :
    img_src = Image.open(r"mire.png")
    if img_src is None:
        print("Error: failed to load source image 'mire.png'. Please ensure the file exists and is a valid image.")
        
    if img_src.size != (1920, 1080):
        print(f"Warning: expected source image of size 1920x1080, but got {img_src.size}. Resizing to fit.")
        img_src = img_src.resize((1920, 1080), resample=Image.BILINEAR)
    
    source_image = np.array(img_src)  # attendue 1920x1080x3

    src_h, src_w = source_image.shape[0], source_image.shape[1]

    # Bilinear sampling utilitaire (retourne pixel RGB)
    def sample_bilinear(img, x, y):
        # x: colonne flottante, y: ligne flottante
        x = np.clip(x, 0.0, img.shape[1] - 1.0)
        y = np.clip(y, 0.0, img.shape[0] - 1.0)
        x0 = np.floor(x).astype(int)
        x1 = np.clip(x0 + 1, 0, img.shape[1] - 1)
        y0 = np.floor(y).astype(int)
        y1 = np.clip(y0 + 1, 0, img.shape[0] - 1)
        # Fractions
        wx = x - x0
        wy = y - y0
        # Lire les quatre pixels
        p00 = img[y0, x0].astype(float)
        p10 = img[y0, x1].astype(float)
        p01 = img[y1, x0].astype(float)
        p11 = img[y1, x1].astype(float)
        # Interpoler
        p0 = p00 * (1 - wx) + p10 * wx
        p1 = p01 * (1 - wx) + p11 * wx
        p = p0 * (1 - wy) + p1 * wy
        return np.clip(p, 0, 255).astype(np.uint8)

    donut_image = np.zeros((h, w, 3), dtype=np.uint8)

    # Échantillonnage vectorisé par liste d'indices valides (plus rapide que double boucle)
    valid_idx = np.where(~np.isnan(uv_mapping[:,:,0]))
    if valid_idx[0].size > 0:
        px = uv_mapping[:,:,0][valid_idx]
        py = uv_mapping[:,:,1][valid_idx]
        # Échantillonner pixel par pixel (on pourrait vectoriser davantage si nécessaire)
        for k in range(px.size):
            j = valid_idx[1][k]
            i = valid_idx[0][k]
            donut_image[i, j] = sample_bilinear(source_image, px[k], py[k])

    # Sauvegarder l'image donut au lieu de bloquer avec plt.show()
    out_path = r"./donut_mapped.png"
    Image.fromarray(donut_image).save(out_path)
    print(f"Donut image saved to: {out_path} (resolution {w}x{h})")
    # Fermer les figures matplotlib pour éviter le blocage interactif
    plt.close('all')