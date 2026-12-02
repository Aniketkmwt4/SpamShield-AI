# Google Colab Execution Guide – SpamShield AI

Use this guide to run **SpamShield AI – Intelligent Spam Detection System** completely in **Google Colab** (bypassing Windows Application Control restrictions on local `.pyd` DLLs).

---

## 1. Open the Notebook in Google Colab

1. Open [Google Colab](https://colab.research.google.com/) in your browser and sign in with your Google account.
2. Click **File → Upload notebook** (or the **Upload** tab in the startup dialog).
3. Select `SpamShield_Colab.ipynb` from `E:\ml project\SpamShield_Colab.ipynb`.
4. Ensure you are connected to a standard Python 3 runtime (click **Connect** in the top-right corner; no GPU is needed).

---

## 2. Upload the Project ZIP

1. Run **Step 1** (the first code cell) in `SpamShield_Colab.ipynb`.
2. When the **Choose Files** button appears below the cell, click it and select **`SpamShield_AI_Colab.zip`** from `E:\ml project\`.
3. Wait until the cell prints:
   - `Project extracted successfully. Working directory: ...`
   - `Verified dataset exists at: data/spam.csv`

*(Note: `SpamShield_AI_Colab.zip` already includes `src/`, `data/spam.csv`, `requirements.txt`, `assets/`, `tests/`, and `docs/`, while excluding `.venv/` and `__pycache__/`.)*

---

## 3. Run Notebook Cells in Exact Order

Run the cells sequentially from top to bottom (**do not skip steps**):

1. **Step 1 – Upload and Extract Project ZIP**: Extracts `SpamShield_AI_Colab.zip` and moves into the project directory.
2. **Step 2 – Install Dependencies & Verify Imports**: Installs `requirements.txt` and checks `numpy`, `pandas`, `scikit-learn`, `streamlit`, `plotly`, `matplotlib`, and `joblib`.
3. **Step 3 – Inspect Dataset (`data/spam.csv`)**: Loads and cleans the UCI SMS Spam Collection and prints exact row/class counts.
4. **Step 4 – Train & Compare Models (`python -m src.train_model`)**: Runs the full training pipeline, selects the best model by validation F1-score, retrains on Train + Validation, evaluates on the untouched test set, and verifies `models/best_model.pkl` and `reports/*` exist.
5. **Step 5 – Display Actual Training & Evaluation Results**: Prints the validation comparison table, test accuracy/precision/recall/F1-score, classification report, and renders `model_comparison.png` and `confusion_matrix.png`.
6. **Step 6 – Run Automated Tests (`python -m unittest discover -s tests -v`)**: Executes the unit test suite against the trained model and dataset.
7. **Step 7 – Launch Streamlit App & Expose via Cloudflare Quick Tunnel**: Starts Streamlit on port `8501` and creates a public Cloudflare Quick Tunnel URL.

---

## 4. Open the Streamlit Public URL

1. After **Step 7** completes, look for the green box / link printed at the bottom of the cell output:
   `https://<random-subdomain>.trycloudflare.com`
2. Click the URL to open **SpamShield AI** in a new browser tab.
3. Keep the Google Colab browser tab open and runtime active while demonstrating or testing the web app. If you close or disconnect the Colab runtime, the tunnel stops.
4. Test all five pages in the Streamlit sidebar:
   - **Home Dashboard**
   - **Spam Detector**
   - **Batch CSV Detection**
   - **Model Analytics**
   - **About Project**

*(Optional: Use **Step 8** to verify background processes are running, or uncomment its download block to download `models/best_model.pkl` and `reports/` back to your computer for college submission.)*

---

## 5. How to Rerun Training Later

- **In the same Colab session (if runtime is still active):**  
  Simply rerun **Step 4** (`python -m src.train_model`), **Step 5** (view updated metrics/charts), **Step 6** (re-run tests), and **Step 7** (automatically restarts Streamlit and refreshes the Cloudflare Quick Tunnel).
- **In a brand-new Colab session (after runtime resets):**  
  Colab resets temporary `/content` storage when a runtime disconnects, so rerun **Steps 1 through 7** from the top and re-upload `SpamShield_AI_Colab.zip`.
