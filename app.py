"""ROADGUARD – application Flask de classification de l'état des routes."""
import json, sqlite3, threading, uuid, zipfile
from pathlib import Path

import joblib
import numpy as np
from flask import Flask, jsonify, render_template, request, send_from_directory

from ml import dataset as DS
from ml.features import LABELS_FR, extract, load_image

BASE = Path(__file__).resolve().parent
UPLOADS, DATA, MODELS = BASE / "uploads", BASE / "data", BASE / "models"
DB = BASE / "history.db"
ALLOWED = {".jpg", ".jpeg", ".png"}

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 1024 * 1024 * 1024  # 1 Go (import ZIP du dataset)
UPLOADS.mkdir(exist_ok=True); DATA.mkdir(exist_ok=True)

MODEL = CLASSES = MODEL_NAME = None
STATE = {"dataset_root": None}
JOB = {"state": "idle", "step": "", "progress": 0, "log": [], "error": None}


def load_model():
    """Charge le modèle ; s'il est absent ou illisible, recrée le modèle de démonstration."""
    global MODEL, CLASSES, MODEL_NAME
    try:
        b = joblib.load(MODELS / "model.joblib")
    except Exception:
        from ml import make_demo_model  # noqa
        make_demo_model.main()
        b = joblib.load(MODELS / "model.joblib")
    MODEL, CLASSES, MODEL_NAME = b["model"], b["classes"], b["name"]


def metrics():
    p = MODELS / "metrics.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def db():
    con = sqlite3.connect(DB)
    con.row_factory = sqlite3.Row
    con.execute("""CREATE TABLE IF NOT EXISTS history(
        id INTEGER PRIMARY KEY AUTOINCREMENT, filename TEXT, stored TEXT,
        label TEXT, confidence REAL, created_at TEXT DEFAULT CURRENT_TIMESTAMP)""")
    return con


@app.get("/")
def index():
    return render_template("index.html")


@app.get("/api/status")
def status():
    m = metrics()
    return jsonify(demo=m.get("demo", False), model=MODEL_NAME, source=m.get("source", ""))


# ---------- Analyse d'une image ----------
@app.post("/api/predict")
def predict():
    f = request.files.get("image")
    if not f or not f.filename:
        return jsonify(error="Aucune image reçue."), 400
    ext = Path(f.filename).suffix.lower()
    if ext not in ALLOWED:
        return jsonify(error="Format non pris en charge. Utilise un fichier JPG, JPEG ou PNG."), 400
    data = f.read()
    if len(data) > 15 * 1024 * 1024:
        return jsonify(error="Image trop lourde (15 Mo maximum)."), 413
    img = load_image(data)
    if img is None:
        return jsonify(error="Ce fichier n'est pas une image lisible."), 400

    proba = MODEL.predict_proba(extract(img).reshape(1, -1))[0]
    k = int(np.argmax(proba)); label = CLASSES[k]
    stored = f"{uuid.uuid4().hex}{ext}"
    (UPLOADS / stored).write_bytes(data)
    with db() as con:
        con.execute("INSERT INTO history(filename, stored, label, confidence) VALUES (?,?,?,?)",
                    (f.filename, stored, label, float(proba[k])))
    return jsonify(filename=f.filename, label=label, label_fr=LABELS_FR[label], confidence=float(proba[k]),
                   scores={LABELS_FR[c]: float(p) for c, p in zip(CLASSES, proba)})


@app.get("/api/history")
def history():
    with db() as con:
        rows = con.execute("SELECT * FROM history ORDER BY id DESC LIMIT 100").fetchall()
    return jsonify([{"id": r["id"], "filename": r["filename"], "url": f"/uploads/{r['stored']}",
                     "label": r["label"], "label_fr": LABELS_FR[r["label"]],
                     "confidence": r["confidence"], "date": r["created_at"]} for r in rows])


@app.delete("/api/history")
def clear_history():
    with db() as con:
        con.execute("DELETE FROM history")
    for p in UPLOADS.glob("*"):
        p.unlink(missing_ok=True)
    return jsonify(ok=True)


@app.get("/api/stats")
def stats():
    with db() as con:
        rows = con.execute("SELECT label, COUNT(*) n FROM history GROUP BY label").fetchall()
    counts = {LABELS_FR[c]: 0 for c in CLASSES}
    for r in rows:
        counts[LABELS_FR[r["label"]]] = r["n"]
    return jsonify(counts=counts, total=sum(counts.values()), model=metrics())


# ---------- Dataset ----------
@app.post("/api/dataset/analyze")
def dataset_analyze():
    j = request.get_json(silent=True) or {}
    path = j.get("path", "").strip().strip('"')
    if not path:
        return jsonify(error="Indique le chemin du dossier du dataset."), 400
    p = Path(path)
    if not p.is_absolute():
        p = BASE / p
    try:
        res = DS.analyze(p, j.get("mapping"))
    except ValueError as e:
        return jsonify(error=str(e)), 400
    STATE["dataset_root"] = Path(res["root"])
    return jsonify(res)


@app.get("/api/dataset/image")
def dataset_image():
    root = STATE["dataset_root"]
    rel = request.args.get("p", "")
    if root is None or not rel:
        return "", 404
    return send_from_directory(root, rel)  # protégé contre la sortie du dossier


@app.post("/api/dataset/upload")
def dataset_upload():
    f = request.files.get("zip")
    if not f or not f.filename.lower().endswith(".zip"):
        return jsonify(error="Choisis un fichier .zip."), 400
    tmp = DATA / f"{uuid.uuid4().hex}.zip"
    f.save(tmp)
    target = DATA / Path(f.filename).stem
    try:
        with zipfile.ZipFile(tmp) as z:
            for m in z.namelist():  # protection « zip-slip »
                if not (target / m).resolve().is_relative_to(target.resolve()):
                    return jsonify(error="ZIP invalide."), 400
            z.extractall(target)
    except zipfile.BadZipFile:
        return jsonify(error="Ce fichier ZIP est corrompu ou n'est pas un vrai ZIP (7z/RAR renommé ?)."), 400
    except NotImplementedError:
        return jsonify(error="Ce ZIP utilise une compression non prise en charge. Extrais-le avec clic droit > Extraire tout, puis colle le chemin du dossier."), 400
    except Exception as e:  # noqa
        return jsonify(error=f"Impossible de lire le ZIP : {e}. Extrais-le toi-même et colle le chemin du dossier."), 400
    finally:
        tmp.unlink(missing_ok=True)
    return jsonify(path=str(target))


# ---------- Entraînement ----------
def _train(data, inc, maxpc, mapping):
    from ml import train as T

    def cb(msg, pct):
        JOB["step"], JOB["progress"] = msg, pct
        JOB["log"].append(msg)
    try:
        T.train_from_dir(data, inc, maxpc, cb, mapping)
        load_model()
        JOB["state"] = "done"
    except Exception as e:  # noqa
        JOB["state"], JOB["error"] = "error", str(e)


@app.post("/api/train")
def train():
    if JOB["state"] == "running":
        return jsonify(error="Un entraînement est déjà en cours."), 409
    j = request.get_json(silent=True) or {}
    p = Path(str(j.get("path", "")).strip().strip('"'))
    if not p.is_absolute():
        p = BASE / p
    if not p.is_dir():
        return jsonify(error="Dossier du dataset introuvable."), 400
    JOB.update(state="running", step="Démarrage…", progress=1, log=[], error=None)
    threading.Thread(target=_train, args=(p, bool(j.get("include_augmented")),
                                          int(j.get("max_per_class") or 0), j.get("mapping")), daemon=True).start()
    return jsonify(ok=True)


@app.get("/api/train/status")
def train_status():
    return jsonify(JOB)


# ---------- Divers ----------
@app.get("/uploads/<path:name>")
def uploads(name):
    return send_from_directory(UPLOADS, name)


@app.get("/model/confusion_matrix.png")
def cm_png():
    return send_from_directory(MODELS, "confusion_matrix.png")


load_model()

if __name__ == "__main__":
    print("\n  ROADGUARD est prêt : ouvre http://127.0.0.1:5000 dans ton navigateur\n")
    app.run(debug=False, threaded=True)
