# ROADGUARD – Des routes plus sûres pour tous

Application web (Flask) qui classe l'état d'une route : **Good** (route normale), **Pothole** (nid-de-poule), **Crack** (fissure).
Pipeline : redimensionnement 128×128 → HOG + histogramme HSV → KNN / Decision Tree / Naive Bayes.

## Lancer
```bash
pip install -r requirements.txt
python app.py
```
Puis ouvre http://127.0.0.1:5000

## Pages de l'application
- **Accueil** : accès rapide.
- **Analyser** : une ou plusieurs photos, classe + score.
- **Dataset** : indique le dossier (ou importe le ZIP) → nombre d'images par classe, taille, formats, exemples, avertissements.
- **Entraînement** : lance l'extraction + la comparaison des 3 modèles, avec barre de progression. Le meilleur modèle devient actif.
- **Statistiques** : photos analysées, scores des modèles, matrice de confusion.
- **Historique** : photos déjà analysées.

## Utiliser le dataset BD-PaveSurface
1. Télécharge et dézippe le dataset.
2. Page **Dataset** : colle le chemin du dossier (ex. `C:\Users\toi\Downloads\BD-PaveSurface`) puis « Analyser le dataset ».
3. Page **Entraînement** : « Lancer l'entraînement ». Pour un test rapide, mets 300 dans « Images par classe ».

Si les dossiers du dataset n'ont pas les noms Good / Pothole / Crack, la page Dataset liste les dossiers trouvés et te laisse choisir la classe de chacun (Route normale, Nid-de-poule, Fissure ou Ignorer).

Les dossiers d'images augmentées ou prétraitées sont ignorés (pas de fuite de données). Séparation 70 % / 15 % / 15 %.

En ligne de commande : `python -m ml.train --data chemin/du/dataset`

## Structure
`app.py` (backend) · `ml/features.py` (HOG + couleurs) · `ml/dataset.py` (analyse du dataset) · `ml/train.py` (entraînement) · `templates/` + `static/` (interface)

ROADGUARD classe l'état visuel apparent de la chaussée ; il ne remplace pas une expertise technique.
