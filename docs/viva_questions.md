# Viva Questions and Answers – SpamShield AI

This guide covers **28 key viva questions** for **Experiment 3 – Spam Detection Filter**, written in clear, straightforward language suitable for a 5th-semester Machine Learning viva.

---

### 1. What is SpamShield AI and what problem does it solve?
**Answer:** SpamShield AI is a Machine Learning-based text classification system that automatically identifies whether an SMS or short text message is **SPAM** (unwanted promotional, phishing, or scam content) or **HAM** (legitimate personal or informational message). It solves the problem of manual filtering and brittle keyword rules, which fail whenever spammers slightly change spelling or phrasing.

### 2. What is the difference between SPAM and HAM?
**Answer:** **SPAM** refers to unsolicited, irrelevant, or malicious messages sent in bulk (e.g., fake prize claims, lottery scams, suspicious links). **HAM** refers to genuine, wanted messages from friends, colleagues, banks, or services.

### 3. Which dataset did you use in this project?
**Answer:** We used the **UCI SMS Spam Collection** dataset, a standard benchmark dataset of labeled English SMS messages classified into two classes: `ham` and `spam`.

### 4. Why did you remove duplicate messages during data cleaning?
**Answer:** Duplicate messages can artificially inflate evaluation metrics if the exact same message appears in both the training set and the validation/test set (a form of data leakage). Removing duplicates ensures the model is tested on truly unseen messages.

### 5. What is NLP (Natural Language Processing) and why is it needed here?
**Answer:** NLP is a branch of AI that enables computers to process and understand human text. Since Machine Learning algorithms require numerical inputs rather than raw text strings, NLP preprocessing and feature extraction convert SMS text into structured numerical vectors.

### 6. What text preprocessing steps does your pipeline perform?
**Answer:** Our `TextCleaner` transformer lowercases all text, replaces URLs (`url`), email addresses (`email`), and currency symbols (`currency`) with standardized tokens, replaces noisy punctuation with spaces so words do not merge, and collapses extra whitespace.

### 7. Why do we convert URLs and currency symbols into tokens instead of deleting them?
**Answer:** In spam detection, the presence of a link (`http://...`) or money symbols (`£`, `$`, `₹`) is a strong indicator of spam. Replacing them with normalized tokens (`url`, `currency`) keeps that useful signal while avoiding thousands of unique random URLs in the vocabulary.

### 8. What is TF-IDF?
**Answer:** **TF-IDF** stands for **Term Frequency – Inverse Document Frequency**. It measures how important a word (or phrase) is to a specific message compared to the entire dataset:
- **TF (Term Frequency):** How often a term appears in a single message.
- **IDF (Inverse Document Frequency):** Downweights common words that appear in almost every message (like "the", "is") and gives higher weight to distinctive words (like "claim", "voucher", "winner").

### 9. What are unigrams and bigrams (`ngram_range=(1, 2)`)?
**Answer:**
- **Unigrams (1-grams):** Single words, e.g., `"free"`, `"prize"`, `"meeting"`.
- **Bigrams (2-grams):** Pairs of consecutive words, e.g., `"free entry"`, `"claim now"`, `"call immediately"`.
Using both unigrams and bigrams captures short phrases and word context, improving spam detection accuracy.

### 10. Why did you use `max_features=5000` and `min_df=2` in TF-IDF?
**Answer:** `min_df=2` ignores rare words/typos that appear in only a single message, reducing noise. `max_features=5000` caps the vocabulary at the top 5,000 most informative terms, keeping memory usage small enough for a 4 GB RAM laptop while preventing overfitting.

### 11. What is `sublinear_tf=True` in `TfidfVectorizer`?
**Answer:** With `sublinear_tf=True`, term frequency is scaled logarithmically ($1 + \log(\text{tf})$) instead of linearly. This prevents a single repeated word in a message from dominating the feature vector.

### 12. What is Supervised Binary Classification?
**Answer:** It is a Machine Learning task where a model learns from labeled examples (`ham` or `spam`) to predict one of two possible categories for new, unseen messages.

### 13. How does Multinomial Naive Bayes work for spam detection?
**Answer:** Multinomial Naive Bayes applies **Bayes' Theorem** with the "naive" assumption that word features are conditionally independent given the class. It calculates the probability of a message being spam or ham based on the product of word likelihoods and prior class probabilities. It is fast, lightweight, and a classic text classification baseline.

### 14. How does Logistic Regression classify text?
**Answer:** Logistic Regression learns a weighted linear combination of TF-IDF features and passes the result through the **sigmoid (logistic) function** to produce a probability between 0 and 1. If the spam probability exceeds 0.5, the message is classified as `spam`; otherwise `ham`.

### 15. How does Linear Support Vector Machine (`LinearSVC`) work?
**Answer:** `LinearSVC` finds the optimal linear hyperplane that separates `ham` and `spam` TF-IDF vectors with the **maximum margin** between the two classes. Because text data is high-dimensional and sparse, linear SVMs typically achieve strong generalization performance.

### 16. Why does `LinearSVC` not show a probability percentage in your app?
**Answer:** `LinearSVC` optimizes a hinge-loss margin and outputs a signed distance (`decision_function`) from the separating hyperplane, **not** a probability. Displaying a raw decision score as a percentage would be statistically misleading. If probabilities are needed with `LinearSVC`, we must wrap it in `CalibratedClassifierCV` (Platt scaling / sigmoid calibration).

### 17. Why did you use a 70% / 15% / 15% stratified train/validation/test split?
**Answer:**
- **70% Training Set:** Used to fit the TF-IDF vocabulary and train all three models.
- **15% Validation Set:** Used to compare the three algorithms fairly and select the best one.
- **15% Untouched Test Set:** Held out completely until the end to get an unbiased estimate of real-world performance.
**Stratification** ensures each split keeps the exact same ratio of spam to ham messages as the full dataset.

### 18. Why did you retrain the winning model on Train + Validation data before final testing?
**Answer:** Once the best algorithm is chosen using the validation set, combining Train + Validation (85% of the data) gives the winning model more labeled examples to learn from before evaluating it **once** on the untouched 15% test set.

### 19. What is Data Leakage and how did you prevent it?
**Answer:** Data leakage occurs when information from the validation or test set accidentally influences training (for example, fitting `TfidfVectorizer` on the entire dataset before splitting). We prevented leakage by placing `TextCleaner`, `TfidfVectorizer`, and the classifier inside a Scikit-learn `Pipeline` and calling `.fit()` only on training data.

### 20. What is a Confusion Matrix?
**Answer:** A confusion matrix is a $2 \times 2$ table showing:
- **True Negatives (TN):** Actual `ham` correctly predicted as `ham`.
- **False Positives (FP):** Actual `ham` wrongly flagged as `spam` (false alarm).
- **False Negatives (FN):** Actual `spam` missed and predicted as `ham`.
- **True Positives (TP):** Actual `spam` correctly caught as `spam`.

### 21. Define Accuracy and explain why Accuracy alone can be misleading in spam detection.
**Answer:** $\text{Accuracy} = \frac{TP + TN}{TP + TN + FP + FN}$. Because ~87% of SMS messages are `ham` and only ~13% are `spam` (class imbalance), a dumb model that predicts everything as `ham` would still get ~87% accuracy while catching 0% of spam. That is why we evaluate Precision, Recall, and F1-score.

### 22. What is Precision and why does it matter in spam filtering?
**Answer:** $\text{Precision} = \frac{TP}{TP + FP}$. It measures: *"Out of all messages flagged as spam, how many were truly spam?"* High precision ensures important legitimate messages (like OTPs or bank alerts) are rarely sent to the spam folder.

### 23. What is Recall and why does it matter in spam filtering?
**Answer:** $\text{Recall} = \frac{TP}{TP + FN}$. It measures: *"Out of all actual spam messages, how many did our model catch?"* High recall ensures phishing and scam texts do not slip into the inbox.

### 24. What is F1-Score and why did you select the best model using Validation F1-Score?
**Answer:** $\text{F1-Score} = 2 \times \frac{\text{Precision} \times \text{Recall}}{\text{Precision} + \text{Recall}}$ (the harmonic mean of Precision and Recall). Because spam datasets are imbalanced and both false positives and false negatives matter, F1-score provides a single balanced metric for selecting the best model.

### 25. What is Overfitting and how does your pipeline reduce it?
**Answer:** Overfitting happens when a model memorizes noise or rare words in the training data and performs poorly on new messages. We reduce overfitting by removing duplicates, setting `min_df=2` and `max_features=5000`, using regularized linear models (`LogisticRegression`, `LinearSVC`) and Laplace smoothing (`alpha=1.0` in `MultinomialNB`), and validating on an unseen split.

### 26. Why did you use Scikit-learn `Pipeline` and `Joblib`?
**Answer:** Wrapping `TextCleaner`, `TfidfVectorizer`, and the classifier into one `Pipeline` guarantees that training and live prediction apply the exact same preprocessing steps. Saving the pipeline with `joblib.dump()` lets Streamlit load the trained model in milliseconds without retraining on every app launch.

### 27. What is Streamlit and why did you choose it for the UI?
**Answer:** Streamlit is an open-source Python framework for turning ML scripts into interactive web apps using pure Python. It avoids separate HTML/JS/backend boilerplate, supports caching (`@st.cache_resource`) for low-RAM responsiveness, and integrates directly with Pandas and Plotly.

### 28. Walk me through the complete end-to-end workflow of SpamShield AI.
**Answer:**
1. Load and standardize the UCI SMS Spam dataset (`spam.csv`).
2. Clean missing/empty rows and remove duplicate messages.
3. Split data using a stratified 70% train / 15% validation / 15% test split.
4. Train three pipelines (`MultinomialNB`, `LogisticRegression`, `LinearSVC`) on the training split.
5. Compare them on the validation split and pick the highest validation F1-score winner.
6. Retrain the winning pipeline on Train + Validation (85%) and evaluate once on the untouched Test set (15%).
7. Save the trained pipeline (`models/best_model.pkl`), metrics (`reports/model_metrics.json`), and plots (`reports/*.png`).
8. Serve real-time single-message prediction, batch CSV detection, and analytics in the Streamlit dashboard.
