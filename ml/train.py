"""Entraîne et compare KNN, Decision Tree et Naive Bayes.

Usage en ligne de commande :
    python -m ml.train --data chemin/vers/BD-PaveSurface
(ou bien depuis la page « Entraînement » de l'application)

Les dossiers d'images « augmentées » ou « prétraitées » sont ignorés par défaut
(pas de fuite de données). Séparation stratifiée 70 % / 15 % / 15 %.
"""
import argparse, json, os, time
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from joblib import Parallel, delayed
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from . import dataset as DS
from .features import CLASSES, LABELS_FR, extract, load_image

EXT = {".jpg", ".jpeg", ".png"}
SKIP_WORDS = ("augment", "preprocess", "pretrait", "prétrait")
MODELS_DIR = Path(__file__).resolve().parent.parent / "models"


def collect(root, include_augmented=False, mapping=None):
    paths, labels = [], []
    for dirpath, _, files in os.walk(root):
        parts = Path(dirpath).relative_to(root).parts
        if not include_augmented and DS.is_extra(parts):
            continue
        cls = DS.resolve(DS.rel_of(parts), parts, mapping)
        if cls is None:
            continue
        for f in files:
            if Path(f).suffix.lower() in EXT:
                paths.append(os.path.join(dirpath, f))
                labels.append(CLASSES.index(cls))
    return paths, np.array(labels)


def _feat(p):
    img = load_image(p)
    return None if img is None else extract(img)


def build_models(n_train=10000):
    return {
        "KNN": Pipeline([("sc", StandardScaler()), ("m", KNeighborsClassifier(n_neighbors=5))]),
        "Decision Tree": Pipeline([("m", DecisionTreeClassifier(max_depth=20, random_state=42))]),
        "Naive Bayes": Pipeline([("sc", StandardScaler()), ("pca", PCA(n_components=max(2, min(100, n_train - 1)), random_state=42)),
                                 ("m", GaussianNB())]),
    }


def score(y, p):
    pr, rc, f1, _ = precision_recall_fscore_support(y, p, average="macro", zero_division=0)
    return {"accuracy": accuracy_score(y, p), "precision": pr, "recall": rc, "f1": f1}


def run(X, y, demo=False, source="", cb=None):
    cb = cb or (lambda msg, pct: print(msg))
    X_tr, X_tmp, y_tr, y_tmp = train_test_split(X, y, test_size=0.30, stratify=y, random_state=42)
    X_va, X_te, y_va, y_te = train_test_split(X_tmp, y_tmp, test_size=0.50, stratify=y_tmp, random_state=42)

    results, fitted = {}, {}
    models = build_models(len(y_tr))
    for i, (name, model) in enumerate(models.items()):
        cb(f"Entraînement : {name}", 70 + i * 8)
        t = time.time()
        model.fit(X_tr, y_tr)
        results[name] = {"validation": score(y_va, model.predict(X_va)),
                         "test": score(y_te, model.predict(X_te)),
                         "train_seconds": round(time.time() - t, 2)}
        fitted[name] = model
        cb(f"{name} : F1 validation {results[name]['validation']['f1']:.3f}, accuracy test {results[name]['test']['accuracy']:.3f}", 70 + i * 8 + 6)

    best = max(results, key=lambda n: results[n]["validation"]["f1"])
    cm = confusion_matrix(y_te, fitted[best].predict(X_te), labels=range(len(CLASSES)))

    MODELS_DIR.mkdir(exist_ok=True)
    joblib.dump({"model": fitted[best], "classes": CLASSES, "name": best}, MODELS_DIR / "model.joblib")
    names = [LABELS_FR[c] for c in CLASSES]
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="YlOrBr", xticklabels=names, yticklabels=names)
    plt.xlabel("Prédit"); plt.ylabel("Réel"); plt.title(f"Matrice de confusion – {best}")
    plt.tight_layout(); plt.savefig(MODELS_DIR / "confusion_matrix.png", dpi=150); plt.close()

    metrics = {"best_model": best, "demo": demo, "source": source,
               "n_samples": int(len(y)), "split": {"train": len(y_tr), "val": len(y_va), "test": len(y_te)},
               "results": results, "confusion_matrix": cm.tolist(),
               "classes": CLASSES, "labels_fr": LABELS_FR}
    (MODELS_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    cb(f"Meilleur modèle : {best}", 100)
    return metrics


def train_from_dir(data, include_augmented=False, max_per_class=0, cb=None, mapping=None):
    cb = cb or (lambda msg, pct: print(msg))
    paths, labels = collect(data, include_augmented, mapping)
    if not paths:
        raise ValueError("Aucune image associée à une classe. Va dans la page Dataset et choisis la classe de chaque dossier.")
    if max_per_class:
        keep = np.concatenate([np.where(labels == k)[0][:max_per_class] for k in range(len(CLASSES))])
        paths, labels = [paths[i] for i in keep], labels[keep]
    missing = [CLASSES[k] for k in range(len(CLASSES)) if not (labels == k).any()]
    if missing:
        raise ValueError("Il manque des images pour la classe : " + ", ".join(LABELS_FR[m] for m in missing) + ". Vérifie l'association des dossiers dans la page Dataset.")
    cb(f"{len(paths)} images à traiter", 2)
    feats, chunk = [], 300
    for s in range(0, len(paths), chunk):
        feats += Parallel(n_jobs=-1)(delayed(_feat)(p) for p in paths[s:s + chunk])
        done = min(s + chunk, len(paths))
        cb(f"Extraction HOG + histogramme : {done}/{len(paths)}", 2 + int(65 * done / len(paths)))
    ok = [i for i, f in enumerate(feats) if f is not None]
    X = np.stack([feats[i] for i in ok]); y = labels[ok]
    return run(X, y, demo=False, source=str(data), cb=cb)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--include-augmented", action="store_true")
    ap.add_argument("--max-per-class", type=int, default=0)
    a = ap.parse_args()
    train_from_dir(a.data, a.include_augmented, a.max_per_class)
