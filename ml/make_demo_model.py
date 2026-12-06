"""Crée un modèle de DÉMONSTRATION sur des images synthétiques, pour que l'application
fonctionne immédiatement. À remplacer par `python -m ml.train --data <dataset>`."""
import cv2, numpy as np
from .features import CLASSES, extract
from .train import run

rng = np.random.default_rng(0)


def base():
    g = rng.integers(95, 140)
    img = np.full((160, 160, 3), g, np.uint8)
    noise = rng.normal(0, 9, img.shape)
    return np.clip(img + noise, 0, 255).astype(np.uint8)


def good():
    img = base()
    x = int(rng.integers(70, 90))
    for y in range(0, 160, 30):
        cv2.line(img, (x, y), (x, y + 14), (210, 210, 210), 3)
    return img


def pothole():
    img = base()
    c = (int(rng.integers(55, 105)), int(rng.integers(55, 105)))
    ax = (int(rng.integers(22, 40)), int(rng.integers(14, 28)))
    cv2.ellipse(img, c, ax, int(rng.integers(0, 180)), 0, 360, (25, 35, 45), -1)
    cv2.ellipse(img, c, (ax[0] + 4, ax[1] + 4), 0, 0, 360, (60, 60, 60), 3)
    return cv2.GaussianBlur(img, (3, 3), 0)


def crack():
    img = base()
    for _ in range(int(rng.integers(2, 5))):
        pt = np.array([rng.integers(0, 160), 0])
        pts = [pt.copy()]
        for _ in range(8):
            pt = pt + [rng.integers(-18, 18), rng.integers(10, 25)]
            pts.append(pt.copy())
        cv2.polylines(img, [np.array(pts, np.int32)], False, (20, 20, 20), int(rng.integers(1, 3)))
    return img


def main():
    gens = {"Good": good, "Pothole": pothole, "Crack": crack}
    X, y = [], []
    for k, c in enumerate(CLASSES):
        for _ in range(200):
            X.append(extract(gens[c]())); y.append(k)
    run(np.stack(X), np.array(y), demo=True, source="images synthétiques")


if __name__ == "__main__":
    main()
