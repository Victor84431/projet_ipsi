# Projet IPSI — Projection sur miroir hémisphérique

Outil de calibration interactive et de déformation d'images/vidéos (projection annulaire) pour projeter une image panoramique sur les 4 murs d'une pièce via un miroir hémisphérique fixé au plafond.

## Architecture du projet

```text
projet_ipsi/
├── main.py                       # Point d'entrée (CLI & lancement)
├── requirements.txt              # Dépendances Python
├── .gitignore                    # Exclusion de .venv/, __pycache__/, etc.
├── data/
│   ├── proj_points_screen.json   # Points de calibration sauvegardés
│   └── uv_mapping.npy            # Artefact conservé (non requis pour le rendu actuel)
├── sources/                      # Dossier dynamique par défaut des médias
└── src/
    ├── config.py                 # Chemins dynamiques (pathlib), constantes & palette
    ├── geometry.py               # Paraboles de Lagrange, split/merge, hit-testing
    ├── storage.py                # Lecture / écriture JSON de la calibration
    ├── media_manager.py          # Scan de sources/, chargement images/vidéos, sélecteur dossier
    ├── renderer.py               # Warping par triangles (OpenCV) + cache de surface
    ├── ui.py                     # Layout et dessin Pygame (boutons, panneau latéral, overlay)
    └── app.py                    # Boucle principale et orchestration des événements
```

## Installation

```bash
python -m venv .venv
# Windows (PowerShell)
.\.venv\Scripts\Activate.ps1
# Linux / macOS
source .venv/bin/activate

pip install -r requirements.txt
```

## Lancement

```bash
# Lancement plein écran standard (chemins relatifs automatiques)
python main.py

# Mode fenêtré (pratique pour développer / déboguer)
python main.py --windowed

# Options avancées
python main.py --force-1080 --media ville.png --sources ./sources --calibration ./data/proj_points_screen.json
```

## Commandes & raccourcis

- **Clic gauche + glisser** : déplacer un sommet (jaune), un point de contrôle horizontal (bleu) ou un point de contrôle vertical (cyan).
- **Flèches directionnelles** : déplacer le dernier point sélectionné de 1 px (**Shift + Flèches** : 10 px).
- **Ajouter / supprimer une ligne horizontale (anneau)** : boutons **`+H`** / **`-H`**, touches **`H`** / **`Shift + H`**, ou **clic droit sur un point de contrôle cyan**.
- **Ajouter / supprimer une ligne verticale (rayon)** : boutons **`+V`** / **`-V`**, touches **`V`** / **`Shift + V`**, ou **clic droit sur un point de contrôle bleu**.
- **Clic droit sur un sommet cerclé d'orange** : supprimer la ligne ajoutée correspondante (**Shift + clic droit** : supprime la ligne horizontale en priorité si le sommet est à l'intersection de deux lignes ajoutées).
- **Touche `S`** ou bouton **Save matrix** : sauvegarder la grille de calibration dans `data/proj_points_screen.json`.
- **Touche `Espace`** ou bouton **Apply Image / Hide Image** : basculer entre la vue calibration et la projection déformée.
- **SOURCE** : ouvrir le panneau latéral pour changer de média (images `.png`, `.jpg`, `.bmp` ou vidéos `.mp4`, navigation possible avec `Haut`/`Bas` et `Entrée`) ou changer de dossier source.
- **Échap** : fermer le panneau `SOURCE` ou quitter l'application.