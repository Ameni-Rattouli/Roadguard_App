"""Prétraitement + extraction de caractéristiques (HOG + histogramme de couleurs)."""
import cv2
import numpy as np
from skimage.feature import hog

IMG_SIZE = (128, 128)
CLASSES = ["Good", "Pothole", "Crack"]  # ordre fixe
LABELS_FR = {"Good": "Route normale", "Pothole": "Nid-de-poule", "Crack": "Fissure"}


def load_image(path_or_bytes):
    """Lit une image (chemin ou bytes) et renvoie un tableau BGR, ou None."""
    if isinstance(path_or_bytes, (bytes, bytearray)):
        arr = np.frombuffer(path_or_bytes, np.uint8)
        return cv2.imdecode(arr, cv2.IMREAD_COLOR)
    arr = np.fromfile(str(path_or_bytes), np.uint8)  # robuste aux chemins unicode
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)


def preprocess(img_bgr):
    """Redimensionne à 128x128."""
    return cv2.resize(img_bgr, IMG_SIZE, interpolation=cv2.INTER_AREA)


def hog_features(img_bgr):
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    return hog(gray, orientations=9, pixels_per_cell=(16, 16),
               cells_per_block=(2, 2), block_norm="L2-Hys")


def color_histogram(img_bgr, bins=(8, 8, 8)):
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1, 2], None, bins, [0, 180, 0, 256, 0, 256])
    hist = cv2.normalize(hist, hist).flatten()
    return hist


def extract(img_bgr):
    """Vecteur final = HOG + histogramme HSV."""
    img = preprocess(img_bgr)
    return np.concatenate([hog_features(img), color_histogram(img)]).astype(np.float32)
