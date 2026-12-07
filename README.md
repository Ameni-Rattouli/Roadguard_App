# ROADGUARD – Intelligent Road Damage Detection

**An AI-powered web application for visual road condition classification.**

ROADGUARD is a Python-based web application designed to analyze road images and classify their visible condition into three categories:

- **Good** – Normal road surface
- **Pothole** – Road surface with potholes
- **Crack** – Road surface with visible cracks

The application combines image processing, machine learning and a Flask web interface to provide an accessible road analysis solution.

---

## Application Screenshots

### 1. Homepage

\<p align="center">   \<img src="screenshots/Home%20Page.png" width="85%" alt="ROADGUARD Homepage">   \<br>   \<strong>Homepage\</strong> \</p>

\<br>

### 2. Dataset

\<p align="center">   \<img src="screenshots/Dataset.png" width="85%" alt="ROADGUARD Dataset">   \<br>   \<strong>Dataset\</strong> \</p>

\<br>

### 3. Analysis

\<p align="center">   \<img src="screenshots/Analyse.png" width="85%" alt="ROADGUARD Analysis">   \<br>   \<strong>Analysis\</strong> \</p>

\<br>

### 4. Statistics

\<p align="center">   \<img src="screenshots/statistique.png" width="85%" alt="ROADGUARD Statistics">   \<br>   \<strong>Statistics\</strong> \</p>
## Application Screenshots

### 1. Homepage

\<p align="center">
&#x20; \<img src="screenshots/Home%20Page.png" width="85%" alt="ROADGUARD Homepage">
&#x20; \<br>
&#x20; \<strong>Homepage\</strong>
\</p>

\<br>\<br>

### 2. Dataset

\<p align="center">
&#x20; \<img src="screenshots/Dataset.png" width="85%" alt="ROADGUARD Dataset">
&#x20; \<br>
&#x20; \<strong>Dataset\</strong>
\</p>

\<br>\<br>

### 3. Analysis

\<p align="center">   \<img src="screenshots/Analyse.png" width="85%" alt="ROADGUARD Analysis">   \<br>   \<strong>Analysis\</strong> \</p>

\<br>\<br>

### 4. Statistics

\<p align="center">
&#x20; \<img src="screenshots/statistique.png" width="85%" alt="ROADGUARD Statistics">
&#x20; \<br>
&#x20; \<strong>Statistics\</strong>
\</p>

---

## Key Features

- **Road Image Classification:** Classifies road images into Good, Pothole and Crack.
- **Dataset Analysis:** Analyzes image folders, formats, sizes and class distribution.
- **Dataset Import:** Supports importing datasets through ZIP archives.
- **Model Training:** Trains and compares three machine learning algorithms.
- **Performance Evaluation:** Displays model metrics and a confusion matrix.
- **Prediction History:** Stores and displays previous analyses.
- **Interactive Dashboard:** Provides statistics and access to application features.

---

## Machine Learning Pipeline

ROADGUARD uses a feature-based image classification pipeline.

```text
Road Image
    |
    v
Image Preprocessing
    |
    v
Resize to 128 × 128
    |
    v
Feature Extraction
    |
    +----------------------+
    |                      |
    v                      v
HOG Features         HSV Histogram
    |                      |
    +----------+-----------+
               |
               v
      Feature Concatenation
               |
               v
       Machine Learning
               |
       +-------+--------+
       |       |        |
       v       v        v
      KNN  Decision   Naive
             Tree     Bayes
               |
               v
      Road Condition Class
               |
               v
       Prediction Result
```

### Feature Extraction

- **HOG (Histogram of Oriented Gradients):** Captures road surface structures, edges and texture information.
- **HSV Color Histogram:** Extracts color distribution information from road images.
- **Feature Combination:** Combines both feature representations into a single feature vector.

### Models Compared

| Algorithm            | Description                               |
| -------------------- | ----------------------------------------- |
| KNN                  | Classification based on nearest neighbors |
| Decision Tree        | Tree-based classification                 |
| Gaussian Naive Bayes | Probabilistic classification              |

The selected model is determined using the validation Macro F1-score.

---

## Dataset

ROADGUARD supports the **BD-PaveSurface** dataset.

The dataset analysis module provides:

- Number of images per class
- Image dimensions and formats
- Dataset size
- Sample image visualization
- Dataset structure validation
- Class mapping when folder names differ from the expected labels

### Dataset Splitting

The dataset is divided into three subsets:

| Subset     | Percentage |
| ---------- | ---------: |
| Training   |        70% |
| Validation |        15% |
| Testing    |        15% |

Augmented or preprocessed image folders are excluded to reduce the risk of data leakage.

---

## Model Evaluation

The application compares the three algorithms and provides evaluation metrics, including:

- Accuracy
- Precision
- Recall
- Macro F1-score
- Confusion Matrix
- Training time

The best model is selected based on validation performance.

---

## Technologies Used

| Category             | Technologies          |
| -------------------- | --------------------- |
| Programming Language | Python                |
| Backend              | Flask                 |
| Image Processing     | OpenCV, scikit-image  |
| Machine Learning     | scikit-learn          |
| Numerical Computing  | NumPy                 |
| Model Persistence    | Joblib                |
| Database             | SQLite                |
| Frontend             | HTML, CSS, JavaScript |

---

## Installation and Execution

### 1. Clone the repository

```bash
git clone https://github.com/Ameni-Rattouli/Roadguard_App.git
cd Roadguard_App
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

### 3. Activate the environment

**Windows:**

```bash
.venv\Scripts\activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the application

```bash
python app.py
```

Open your browser:

[http://127.0.0.1:5000](http://127.0.0.1:5000)

---

## Training with a Custom Dataset

1. Download and extract the BD-PaveSurface dataset.
2. Open the **Dataset** page.
3. Enter the dataset folder path or import a ZIP archive.
4. Analyze the dataset and map folders to the corresponding classes.
5. Open the **Training** page.
6. Start the training process.

For a quick test, you can limit the number of images per class.

You can also train directly from the command line:

```bash
python -m ml.train --data path/to/dataset
```

---

## Project Structure

```text
Roadguard_App/
│
├── app.py
├── ml/
│   ├── features.py
│   ├── dataset.py
│   └── train.py
│
├── models/
│   ├── model.joblib
│   ├── metrics.json
│   └── confusion_matrix.png
│
├── templates/
├── static/
├── screenshots/
│   ├── Analyse.png
│   ├── Dataset.png
│   ├── Home Page.png
│   └── statistique.png
│
├── requirements.txt
└── README.md
```

---

## Limitations and Future Improvements

ROADGUARD focuses on visual road surface classification. Its predictions should not be considered a substitute for professional road inspection.

Potential improvements include:

- Deep learning approaches such as CNNs and Vision Transformers.
- Object detection and road damage localization.
- Damage severity estimation.
- Geographical road damage mapping.
- Deployment and evaluation using real-world road inspection data.

---

## Author

**Ameni Rattouli**

---

*ROADGUARD – Towards safer roads through Artificial Intelligence.*
