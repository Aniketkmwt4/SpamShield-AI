# SpamShield AI – Intelligent Spam Detection System

> **5th-Semester Machine Learning Lab — Experiment 3: Spam Detection Filter**

SpamShield AI is an end-to-end, lightweight Machine Learning and Natural Language Processing (NLP) web application built with **Scikit-learn** and **Streamlit**. It classifies SMS and short text messages into **SPAM** or **HAM** (legitimate) using TF-IDF feature extraction and compares three classic classification algorithms without data leakage.

---

## Features

- **Real UCI SMS Spam Collection Support**: Automatically downloads the UCI SMS Spam Collection dataset (or loads a manually placed `data/spam.csv` / `SMSSpamCollection` file across common schemas).
- **Leakage-Free NLP Pipeline**: Combines custom text normalization (`TextCleaner`) and TF-IDF vectorization (`unigrams + bigrams`, `max_features=5000`, `min_df=2`, `sublinear_tf=True`) inside a single Scikit-learn `Pipeline`.
- **Three-Model Comparison & Honest Selection**:
  - Multinomial Naive Bayes (`MultinomialNB`)
  - Logistic Regression (`LogisticRegression`)
  - Linear Support Vector Machine (`LinearSVC`)
  - Uses a stratified **70% Train / 15% Validation / 15% Test** split. Selects the best model by **Validation F1-Score**, retrains it on **Train + Validation**, and evaluates **once** on the untouched Test set.
- **Statistically Honest Probability Display**: Displays probabilities only when the selected model natively supports `predict_proba` (never turns raw `LinearSVC` decision margins into fake percentages).
- **Multi-Page Streamlit Dashboard**:
  - **Home Dashboard**: KPI cards, dataset distribution chart, and model comparison chart.
  - **Spam Detector**: Real-time single-message prediction with example buttons and preprocessed text preview.
  - **Batch CSV Detection**: Upload CSVs, auto-detect or choose the text column, inspect counts, and download predictions.
  - **Model Analytics**: Validation table, untouched test metrics, confusion matrix, classification report, and saved plots.
  - **About Project**: Complete technical summary for lab demonstration and viva preparation.

---

## Technology Stack

- **Language**: Python 3
- **Data Processing**: Pandas, NumPy
- **Machine Learning & NLP**: Scikit-learn
- **Model Persistence**: Joblib
- **Web Interface**: Streamlit
- **Visualizations**: Plotly, Matplotlib

---

## Folder Structure

```text
ml project/
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── data/
│   └── spam.csv
│
├── models/
│   └── best_model.pkl
│
├── src/
│   ├── __init__.py
│   ├── data_preprocessing.py
│   ├── train_model.py
│   ├── predict.py
│   └── evaluate.py
│
├── assets/
│   └── style.css
│
├── reports/
│   ├── model_metrics.json
│   ├── confusion_matrix.png
│   └── model_comparison.png
│
├── docs/
│   ├── project_report.md
│   └── viva_questions.md
│
└── tests/
    └── test_pipeline.py
```

---

## Installation Instructions (Windows)

Run all commands from the project root directory (`e:\ml project`):

```powershell
# 1. Create a virtual environment (one-time setup)
python -m venv .venv

# 2. Activate the virtual environment
.\.venv\Scripts\Activate.ps1

# 3. Install lightweight dependencies
pip install -r requirements.txt
```

*(Note: If the `python` alias in PowerShell points to the Microsoft Store stub on your machine, use `.venv\Scripts\python.exe` directly after creating the virtual environment.)*

---

## Dataset Instructions

1. **Automatic Download**: When you run `python -m src.train_model`, the script automatically downloads the **UCI SMS Spam Collection** dataset and saves it to `data/spam.csv` if it is not already present.
2. **Manual Setup (Offline)**:
   - Download the SMS Spam Collection dataset from the [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/228/sms+spam+collection) or Kaggle.
   - Place the file at `data/spam.csv` (supports `label,message`, `v1,v2`, `Category,Message`, or headerless tab-separated `SMSSpamCollection`).

---

## Model Training

Run the training and evaluation pipeline from the project root:

```powershell
python -m src.train_model
```

This will:
- Load and clean `data/spam.csv` (removing missing values and duplicate messages)
- Split data into stratified 70% train / 15% validation / 15% test sets
- Train Multinomial Naive Bayes, Logistic Regression, and LinearSVC
- Select the winner by validation F1-score, retrain on Train+Val, and test once on the untouched test set
- Save `models/best_model.pkl`, `reports/model_metrics.json`, `reports/confusion_matrix.png`, and `reports/model_comparison.png`

---

## Running the Streamlit Application

```powershell
streamlit run app.py
```

Then open the local URL printed in the terminal (usually `http://localhost:8501`).

---

## Documentation

- [Project Report](docs/project_report.md)
- [Viva Questions & Answers (28 Questions)](docs/viva_questions.md)
