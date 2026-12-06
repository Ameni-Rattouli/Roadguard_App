"""Analyse d'un dossier dataset et association dossier -> classe."""
import os
from collections import Counter
from pathlib import Path

from .features import CLASSES, LABELS_FR, load_image

EXT = {".jpg", ".jpeg", ".png"}
SKIP_WORDS = ("augment", "preprocess", "pretrait", "prétrait")

ALIASES = [  # ordre important : pothole avant crack avant good
    ("Pothole", ("pothole", "pot_hole", "pot hole", "nid")),
    ("Crack", ("crack", "fissur")),
    ("Good", ("good", "normal", "intact", "healthy", "smooth", "no_defect", "no defect",
              "sound", "undamaged", "clean", "bon")),
]


def guess_class(parts):
    """Devine la classe d'un dossier d'après son nom (ou celui de ses parents)."""
    for p in reversed(parts):
        n = p.lower()
        for cls, keys in ALIASES:
            if any(k in n for k in keys):
                return cls
    return None


def is_extra(parts):
    return any(w in p.lower() for p in parts for w in SKIP_WORDS)


def resolve(rel, parts, mapping=None):
    """Classe retenue pour un dossier : choix de l'utilisateur sinon devinette."""
    if mapping and rel in mapping:
        return mapping[rel] or None
    return guess_class(parts)


def rel_of(parts):
    return "/".join(parts) if parts else "."


def analyze(root, mapping=None):
    root = Path(root)
    if not root.is_dir():
        raise ValueError(f"Dossier introuvable : {root}")
    stats = {c: {"original": 0, "extra": 0} for c in CLASSES}
    samples = {c: [] for c in CLASSES}
    folders, probe = [], []
    fmts = Counter()
    size = 0
    for dp, _, files in os.walk(root):
        parts = Path(dp).relative_to(root).parts
        imgs = [f for f in files if Path(f).suffix.lower() in EXT]
        if not imgs:
            continue
        rel = rel_of(parts)
        extra = is_extra(parts)
        cls = resolve(rel, parts, mapping)
        for f in imgs:
            fmts[Path(f).suffix.lower().lstrip(".")] += 1
            size += (Path(dp) / f).stat().st_size
        folders.append({"path": rel, "n": len(imgs), "extra": extra, "cls": cls or ""})
        if cls is None:
            continue
        if extra:
            stats[cls]["extra"] += len(imgs)
            continue
        stats[cls]["original"] += len(imgs)
        for f in imgs:
            if len(samples[cls]) < 8:
                samples[cls].append("/".join([*parts, f]))
            if len(probe) < 24:
                probe.append(Path(dp) / f)
    dims = Counter()
    for p in probe:
        img = load_image(p)
        if img is not None:
            dims[f"{img.shape[1]}×{img.shape[0]}"] += 1
    orig = {c: stats[c]["original"] for c in CLASSES}
    total = sum(orig.values())
    warnings = []
    if total == 0:
        warnings.append("Aucun dossier n'est associé à une classe. Choisis la classe de chaque dossier dans la liste « Dossiers trouvés », puis clique sur « Appliquer ».")
    elif min(orig.values()) == 0:
        warnings.append("Une classe n'a aucune image : il en faut au moins un dossier pour chacune des trois classes.")
    if any(s["extra"] for s in stats.values()):
        warnings.append("Des dossiers d'images augmentées ou prétraitées ont été détectés. Ils sont ignorés à l'entraînement pour éviter toute fuite de données.")
    if total and min(orig.values()) > 0 and min(orig.values()) < 0.6 * max(orig.values()):
        warnings.append("Les classes ne sont pas équilibrées. Compare le F1-score, pas seulement l'accuracy.")
    return {
        "root": str(root), "total_original": total,
        "total_extra": sum(s["extra"] for s in stats.values()),
        "size_mb": round(size / 1048576, 1),
        "classes": [{"key": c, "label": LABELS_FR[c], **stats[c]} for c in CLASSES],
        "formats": dict(fmts), "dims": dict(dims.most_common(3)),
        "folders": sorted(folders, key=lambda f: f["path"])[:80],
        "samples": samples, "warnings": warnings,
    }
