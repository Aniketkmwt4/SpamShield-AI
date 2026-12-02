# Experiment 3: Spam Detection Filter — Project Report

---

## 1. Title
**SpamShield AI – Intelligent Spam Detection System**  
*(5th-Semester Machine Learning Lab — Experiment 3: Spam Detection Filter)*

---

## 2. Abstract
Unwanted SMS spam, phishing links, and fraudulent promotional messages pose a persistent security and usability challenge on mobile networks. **SpamShield AI** is a lightweight, end-to-end Machine Learning and Natural Language Processing (NLP) classification system built with Python, Scikit-learn, and Streamlit. Using the **UCI SMS Spam Collection** dataset, the system removes missing and duplicate messages, normalizes text while preserving spam signals (URLs, email addresses, and currency tokens), extracts unigram and bigram TF-IDF features inside a leakage-free Scikit-learn `Pipeline`, and compares three classic algorithms: **Multinomial Naive Bayes**, **Logistic Regression**, and **Linear Support Vector Machine (`LinearSVC`)** across a stratified 70% / 15% / 15% train/validation/test split. The best model is selected strictly by validation F1-score, retrained on combined training and validation data, evaluated once on the untouched test set, persisted via Joblib, and served through an interactive multi-page Streamlit dashboard.

---

## 3. Introduction
Short Message Service (SMS) remains widely used for banking alerts, one-time passwords (OTPs), and personal communication, making it an attractive target for spammers and attackers. Early rule-based filters relied on manually curated blacklists of words such as `"free"` or `"winner"`, which fail when phrasing changes or legitimate messages happen to use common words. Supervised Machine Learning solves this by learning statistical patterns across thousands of labeled examples.

---

## 4. Problem Statement
Given a raw text message $x$, design and implement an automated binary classification system that maps $x \rightarrow \{\text{ham}, \text{spam}\}$ with high precision and recall, prevents train/test data leakage, runs comfortably within a 4 GB RAM hardware budget, and exposes both single-message and batch CSV prediction through a clean web interface.

---

## 5. Objectives
1. Collect and clean the UCI SMS Spam Collection dataset (`ham` vs `spam`), removing missing entries and duplicate messages.
2. Build a reusable NLP preprocessing and TF-IDF feature extraction pipeline (`ngram_range=(1, 2)`, `max_features=5000`, `min_df=2`, `sublinear_tf=True`).
3. Train and compare **Multinomial Naive Bayes**, **Logistic Regression**, and **LinearSVC** on a stratified 70% / 15% / 15% split.
4. Select the best model using **Validation F1-Score**, retrain on Train + Validation data, and evaluate once on the untouched Test set.
5. Persist the winning pipeline using Joblib and generate JSON metrics and Matplotlib report charts.
6. Build a responsive Streamlit application featuring a Home Dashboard, Spam Detector, Batch CSV Detection, Model Analytics, and About Project documentation.

---

## 6. Dataset Description
- **Source:** UCI Machine Learning Repository — SMS Spam Collection (`data/spam.csv`).
- **Observed Raw Dataset Size:** `5,574` messages (`4,827` ham, `747` spam).
- **Observed Cleaned Dataset Size (after deduplication):** `5,160` unique messages:
  - **Ham (Legitimate):** `4,518` messages (`87.56%`)
  - **Spam:** `642` messages (`12.44%`)
  - **Duplicates Removed:** `414` exact duplicate messages
- **Class Imbalance Note:** Because ham messages vastly outnumber spam messages (~87.6% vs ~12.4%), accuracy alone is insufficient; precision, recall, and F1-score are critical.

---

## 7. Technologies Used
| Component | Technology | Purpose |
|---|---|---|
| Programming Language | Python 3 | Core logic and modular architecture |
| Data Handling | Pandas, NumPy | Dataset loading, cleaning, tabular analytics |
| Machine Learning & NLP | Scikit-learn | `Pipeline`, `TfidfVectorizer`, classifiers, metrics |
| Model Serialization | Joblib | Saving and loading `models/best_model.pkl` |
| Web Interface | Streamlit | Multi-page interactive UI |
| Visualization | Plotly, Matplotlib | Interactive charts and static report plots |

---

## 8. System Architecture / Workflow

```text
[data/spam.csv]
      │
      ▼
[Load & Clean Data] ──► Normalize labels ('ham'/'spam'), drop blanks & duplicates
      │
      ▼
[Stratified 70/15/15 Split] ──► Train (70%) | Validation (15%) | Untouched Test (15%)
      │
      ▼
[Scikit-learn Pipeline (Train Only)]
  ├─ TextCleaner (lowercase, url/email/currency tokens, whitespace cleanup)
  ├─ TfidfVectorizer (1-2 grams, max_features=5000, min_df=2, sublinear_tf=True)
  └─ Candidate Classifiers: MultinomialNB, LogisticRegression, LinearSVC
      │
      ▼
[Validation Comparison] ──► Select best model by Validation F1-Score
      │
      ▼
[Retrain Winner on Train + Validation (85%)]
      │
      ▼
[Single Evaluation on Untouched Test Set (15%)]
      │
      ├──► models/best_model.pkl (Joblib Pipeline)
      ├──► reports/model_metrics.json
      ├──► reports/confusion_matrix.png
      └──► reports/model_comparison.png
      │
      ▼
[Streamlit Web App (app.py)] ──► Home | Detector | Batch CSV | Analytics | About
```

---

## 9. Data Preprocessing
Implemented in `src/data_preprocessing.py`:
1. **Schema Standardization:** Automatically detects common column layouts (`label`/`message`, `v1`/`v2`, `Category`/`Message`, or headerless tab-separated UCI files).
2. **Label Normalization & Cleaning:** Strips whitespace, normalizes labels into `ham` and `spam`, removes empty/missing records, and drops duplicate messages to prevent leakage across splits.
3. **Text Normalization (`TextCleaner`):**
   - Converts text to lowercase.
   - Replaces URLs (`https://...`, `www....`) with `" url "`.
   - Replaces email addresses with `" email "`.
   - Replaces currency symbols (`£`, `$`, `€`, `₹`) with `" currency "`.
   - Replaces remaining punctuation with spaces so adjacent words do not merge, then collapses repeated whitespace.

---

## 10. TF-IDF Feature Extraction
Implemented inside `src/train_model.py` using Scikit-learn's `TfidfVectorizer`:
- **`ngram_range=(1, 2)`**: Extracts both single words (unigrams) and two-word phrases (bigrams such as `"free entry"`, `"claim now"`).
- **`max_features=5000`**: Keeps memory footprint low (4 GB RAM friendly) and prevents overfitting to rare tokens.
- **`min_df=2`**: Ignores tokens appearing in fewer than 2 training messages.
- **`sublinear_tf=True`**: Applies logarithmic term-frequency scaling ($1 + \log(\text{tf})$) so repeated words do not skew weights excessively.
- **Data Leakage Prevention:** `TfidfVectorizer` is placed inside the `Pipeline` and fitted **only** on training data.

---

## 11. Algorithms Used
1. **Multinomial Naive Bayes (`MultinomialNB(alpha=1.0)`):** Generative probabilistic model applying Bayes' theorem over TF-IDF term features. Fast and effective for text classification.
2. **Logistic Regression (`LogisticRegression(max_iter=1000)`):** Discriminative linear classifier optimizing log-loss and producing calibrated class probabilities via `predict_proba`.
3. **Linear Support Vector Machine (`LinearSVC()`):** Maximum-margin hyperplane classifier well-suited for high-dimensional sparse TF-IDF vectors. *(Note: `LinearSVC` does not natively output calibrated probabilities; `src/predict.py` checks `hasattr(model, "predict_proba")` and never displays raw decision margins as percentages. If probabilities are required with `LinearSVC`, `CalibratedClassifierCV` should be applied.)*

---

## 12. Training and Testing Methodology
1. **Stratified Split:** `train_test_split(..., stratify=y, random_state=42)` partitions the cleaned dataset into 70% Train, 15% Validation, and 15% Test while maintaining the exact spam/ham ratio across all splits.
2. **Model Comparison:** Each of the 3 candidate pipelines is fitted on the 70% training split and scored on the 15% validation split.
3. **Model Selection:** The model with the highest validation **F1-score** (on the `spam` class) is selected.
4. **Final Retraining & Untouched Testing:** A fresh pipeline of the selected architecture is trained on combined Train + Validation data (85%) and evaluated **once** on the untouched 15% test set.

---

## 13. Evaluation Metrics
- **Accuracy:** $\frac{TP + TN}{TP + TN + FP + FN}$ — overall fraction of correctly classified messages.
- **Precision (Spam):** $\frac{TP}{TP + FP}$ — proportion of predicted spam messages that are truly spam (controls false alarms).
- **Recall (Spam):** $\frac{TP}{TP + FN}$ — proportion of actual spam messages caught by the filter (controls missed spam).
- **F1-Score (Spam):** $2 \cdot \frac{\text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}}$ — harmonic mean of Precision and Recall, ideal for imbalanced spam detection.
- **Confusion Matrix:** $2 \times 2$ breakdown of True Negatives, False Positives, False Negatives, and True Positives.

---

## 14. Actual Experimental Results
> **Status: Pending Local Execution on Target Environment**  
> During build verification in the current environment, **Windows Application Control** blocked unsigned C/Cython `.pyd` extensions inside `pandas` and `scikit-learn` (`ImportError: DLL load failed ... An Application Control policy has blocked this file`), preventing `python -m src.train_model` from executing here. In accordance with academic and engineering integrity, **no metrics have been fabricated**.

Once `python -m src.train_model` runs in an environment where `pandas` and `scikit-learn` DLLs are permitted, record the actual printed values from `reports/model_metrics.json` below:

### Validation Set Comparison (70% Train / 15% Validation)
| Algorithm | Accuracy | Precision (Spam) | Recall (Spam) | F1-Score (Spam) |
|---|---:|---:|---:|---:|
| Multinomial Naive Bayes | *Pending run* | *Pending run* | *Pending run* | *Pending run* |
| Logistic Regression | *Pending run* | *Pending run* | *Pending run* | *Pending run* |
| Linear SVM (`LinearSVC`) | *Pending run* | *Pending run* | *Pending run* | *Pending run* |

### Final Untouched Test Set Results (Selected Model Retrained on Train + Val)
- **Selected Model:** *Pending run (`reports/model_metrics.json` -> `selected_model_name`)*
- **Test Accuracy:** *Pending run*
- **Test Precision (Spam):** *Pending run*
- **Test Recall (Spam):** *Pending run*
- **Test F1-Score (Spam):** *Pending run*

---

## 15. Screenshots
After running `python -m src.train_model` and `streamlit run app.py`, attach screenshots of:
1. Generated static charts: `reports/model_comparison.png` and `reports/confusion_matrix.png`
2. Streamlit **Home Dashboard**
3. Streamlit **Spam Detector** (SPAM and HAM predictions)
4. Streamlit **Batch CSV Detection**
5. Streamlit **Model Analytics**

---

## 16. Conclusion
SpamShield AI demonstrates a clean, modular, leakage-free Machine Learning workflow for SMS spam detection. By encapsulating preprocessing (`TextCleaner`) and TF-IDF vectorization (`unigrams + bigrams`) inside a Scikit-learn `Pipeline`, comparing three distinct classifiers on a dedicated validation split, and evaluating the final retrained model once on an untouched test set, the project adheres to sound ML engineering principles while staying lightweight for resource-constrained systems.

---

## 17. Future Scope
- Wrap `LinearSVC` in `CalibratedClassifierCV` when probability estimates are desired alongside maximum-margin classification.
- Expand training data to include multilingual SMS messages and modern messaging app phishing patterns.
- Incorporate character n-grams (`analyzer='char_wb'`) to improve robustness against deliberate obfuscation (e.g., `"fr33"`, `"w1n"`).
- Add feedback logging so users can flag misclassifications for periodic model retraining.

---

## 18. References
1. Almeida, T. A., Gómez Hidalgo, J. M., & Yamakami, A. (2011). *Contributions to the Study of SMS Spam Filtering: New Collection and Results.* UCI Machine Learning Repository: [SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection).
2. Pedregosa, F. et al. (2011). *Scikit-learn: Machine Learning in Python.* JMLR 12, pp. 2825–2830.
3. Streamlit Documentation: https://docs.streamlit.io/
4. Plotly Python Graphing Library: https://plotly.com/python/
