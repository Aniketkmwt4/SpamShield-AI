"""SpamShield AI – Intelligent Spam Detection System (Streamlit Web App)."""
from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.data_preprocessing import MESSAGE_ALIASES, clean_text
from src.predict import (
    DEFAULT_METRICS_PATH,
    DEFAULT_MODEL_PATH,
    load_metrics,
    load_trained_model,
    predict_batch,
    predict_message,
)

STYLE_PATH = Path("assets/style.css")

EXAMPLE_MESSAGES = {
    "Spam: Prize Winner": (
        "CONGRATULATIONS! You have been selected for a FREE £1000 cash prize! "
        "Reply WIN now or visit http://claim-prize-now.example to collect your reward."
    ),
    "Spam: Urgent Account Alert": (
        "URGENT! Your mobile account has won a guaranteed $500 voucher. "
        "Call 09061701461 immediately to claim before midnight. T&Cs apply."
    ),
    "Ham: Class / Study Note": (
        "Hey, are we still meeting in the library at 4 pm to finish the ML lab report?"
    ),
    "Ham: Personal Message": (
        "I just reached home safely. Let me know once you finish dinner and we can call."
    ),
}


st.set_page_config(
    page_title="SpamShield AI | Intelligent Spam Detection",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)


def inject_custom_css() -> None:
    """Load custom CSS from assets/style.css if present."""
    if STYLE_PATH.exists():
        css = STYLE_PATH.read_text(encoding="utf-8")
        st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


@st.cache_resource
def get_cached_model(model_path_str: str) -> Any:
    """Load and cache the trained Scikit-learn pipeline in memory."""
    return load_trained_model(Path(model_path_str))


def get_model_and_metrics() -> tuple[Any | None, dict[str, Any] | None, str | None]:
    """Safely load the saved model and evaluation metrics without retraining."""
    metrics = load_metrics(DEFAULT_METRICS_PATH)
    if not DEFAULT_MODEL_PATH.exists():
        return (
            None,
            metrics,
            "Trained model file (`models/best_model.pkl`) was not found. "
            "Run `python -m src.train_model` in your terminal to train and save the model first.",
        )
    try:
        model = get_cached_model(str(DEFAULT_MODEL_PATH))
        return model, metrics, None
    except Exception as exc:
        return None, metrics, f"Failed to load saved model: {exc}"


def render_kpi_card(label: str, value: str, subtext: str = "") -> None:
    """Render a styled KPI card using HTML."""
    sub_html = f'<div class="kpi-sub">{subtext}</div>' if subtext else ""
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_missing_model_notice(error_message: str) -> None:
    """Display clear instructions when the model has not been trained yet."""
    st.error(error_message)
    st.info(
        "To train the ML pipeline and generate metrics/reports, run this command from the project root:\n\n"
        "```bash\npython -m src.train_model\n```\n\n"
        "Once training finishes, refresh this page."
    )


def render_home_dashboard(metrics: dict[str, Any] | None, model_error: str | None) -> None:
    """Render the Home Dashboard page."""
    st.markdown(
        """
        <div class="hero-banner">
            <div class="hero-badge">5th Semester ML Lab · Experiment 3</div>
            <h1 class="hero-title">SpamShield AI – Intelligent Spam Detection System</h1>
            <p class="hero-subtitle">
                End-to-end NLP &amp; Scikit-learn classification system trained on the UCI SMS Spam Collection
                using TF-IDF (unigrams + bigrams) and validated across Multinomial Naive Bayes,
                Logistic Regression, and LinearSVC.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if model_error or not metrics:
        render_missing_model_notice(
            model_error or "Evaluation metrics (`reports/model_metrics.json`) not found. Run `python -m src.train_model`."
        )
        return

    stats = metrics["dataset_stats"]
    test_res = metrics["test_results"]
    selected_model = metrics["selected_model_name"]

    col1, col2, col3, col4, col5 = st.columns(5)
    with col1:
        render_kpi_card(
            "Dataset Messages",
            f"{stats['total_messages']:,}",
            f"Raw: {stats['raw_rows']:,} · Deduped: {stats['duplicates_removed']:,}",
        )
    with col2:
        render_kpi_card(
            "Ham (Legitimate)",
            f"{stats['ham_count']:,}",
            f"{stats['ham_percentage']:.2f}% of dataset",
        )
    with col3:
        render_kpi_card(
            "Spam Messages",
            f"{stats['spam_count']:,}",
            f"{stats['spam_percentage']:.2f}% of dataset",
        )
    with col4:
        render_kpi_card(
            "Best Model",
            selected_model.replace(" (LinearSVC)", ""),
            "Selected via Validation F1",
        )
    with col5:
        render_kpi_card(
            "Test Accuracy / F1",
            f"{test_res['accuracy'] * 100:.2f}%",
            f"Test F1-Score: {test_res['f1_score'] * 100:.2f}%",
        )

    st.markdown("<div style='height: 1rem;'></div>", unsafe_allow_html=True)

    chart_col1, chart_col2 = st.columns([1, 1.35])

    with chart_col1:
        st.subheader("Dataset Class Distribution")
        dist_df = pd.DataFrame(
            {
                "Class": ["Ham (Legitimate)", "Spam"],
                "Count": [stats["ham_count"], stats["spam_count"]],
            }
        )
        fig_dist = px.pie(
            dist_df,
            names="Class",
            values="Count",
            hole=0.52,
            color="Class",
            color_discrete_map={"Ham (Legitimate)": "#10b981", "Spam": "#ef4444"},
        )
        fig_dist.update_traces(textinfo="percent+value", textfont_size=13)
        fig_dist.update_layout(
            margin=dict(t=20, b=20, l=10, r=10),
            legend=dict(orientation="h", yanchor="bottom", y=-0.12, xanchor="center", x=0.5),
            height=360,
        )
        st.plotly_chart(fig_dist, use_container_width=True)

    with chart_col2:
        st.subheader("Validation Model Comparison")
        val_df = pd.DataFrame(metrics["validation_results"])
        melted = val_df.melt(
            id_vars="model",
            value_vars=["accuracy", "precision", "recall", "f1_score"],
            var_name="Metric",
            value_name="Score",
        )
        melted["Score (%)"] = (melted["Score"] * 100).round(2)
        melted["Metric"] = melted["Metric"].replace(
            {
                "accuracy": "Accuracy",
                "precision": "Precision",
                "recall": "Recall",
                "f1_score": "F1-Score",
            }
        )
        fig_comp = px.bar(
            melted,
            x="model",
            y="Score (%)",
            color="Metric",
            barmode="group",
            text="Score (%)",
            color_discrete_sequence=["#2563eb", "#0ea5e9", "#f59e0b", "#10b981"],
        )
        fig_comp.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
        fig_comp.update_layout(
            xaxis_title="Algorithm",
            yaxis_title="Score (%)",
            yaxis=dict(range=[0, 109]),
            margin=dict(t=20, b=20, l=10, r=10),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            height=360,
        )
        st.plotly_chart(fig_comp, use_container_width=True)

    with st.expander("Dataset Cleaning & Split Summary", expanded=False):
        split = metrics["split_summary"]
        tfidf = metrics["tfidf_config"]
        c1, c2, c3 = st.columns(3)
        c1.write(
            f"**Cleaning Summary**\n"
            f"- Raw rows loaded: `{stats['raw_rows']:,}`\n"
            f"- Missing/empty removed: `{stats['missing_or_empty_removed']:,}`\n"
            f"- Duplicates removed: `{stats['duplicates_removed']:,}`\n"
            f"- Final clean rows: `{stats['total_messages']:,}`"
        )
        c2.write(
            f"**Stratified Split (70 / 15 / 15)**\n"
            f"- Training set: `{split['train_samples']:,}` ({split['train_ratio']*100:.1f}%)\n"
            f"- Validation set: `{split['validation_samples']:,}` ({split['validation_ratio']*100:.1f}%)\n"
            f"- Untouched Test set: `{split['test_samples']:,}` ({split['test_ratio']*100:.1f}%)\n"
            f"- Retrained on Train+Val: `{split['train_val_retrain_samples']:,}`"
        )
        c3.write(
            f"**TF-IDF Configuration**\n"
            f"- N-gram range: `{tuple(tfidf['ngram_range'])}`\n"
            f"- Max features: `{tfidf['max_features']:,}`\n"
            f"- Fitted vocabulary: `{tfidf['fitted_vocabulary_size']:,}`\n"
            f"- Sublinear TF: `{tfidf['sublinear_tf']}`"
        )


def render_spam_detector(model: Any | None, metrics: dict[str, Any] | None, model_error: str | None) -> None:
    """Render the single-message Spam Detector page."""
    st.title("🔍 Live SMS Spam Detector")
    st.write("Test any SMS or short text message using the trained SpamShield AI pipeline.")

    if model_error or model is None:
        render_missing_model_notice(model_error or "Model unavailable.")
        return

    if "detector_input" not in st.session_state:
        st.session_state["detector_input"] = ""

    st.markdown("**Try an example message:**")
    btn_cols = st.columns(len(EXAMPLE_MESSAGES) + 1)
    for idx, (label, sample_text) in enumerate(EXAMPLE_MESSAGES.items()):
        if btn_cols[idx].button(label, use_container_width=True):
            st.session_state["detector_input"] = sample_text
    if btn_cols[-1].button("Clear", use_container_width=True):
        st.session_state["detector_input"] = ""

    message_text = st.text_area(
        "Enter message text:",
        key="detector_input",
        height=140,
        placeholder="Paste or type an SMS message here (e.g., promotional offer or normal personal text)...",
    )

    predict_clicked = st.button("Predict Message", type="primary")

    if predict_clicked:
        if not message_text or not message_text.strip():
            st.warning("Please enter a non-empty message before clicking Predict.")
            return

        try:
            result = predict_message(message_text, model=model)
        except Exception as exc:
            st.error(f"Prediction failed: {exc}")
            return

        model_name = metrics["selected_model_name"] if metrics else type(model.named_steps["classifier"]).__name__

        if result["is_spam"]:
            st.markdown(
                f"""
                <div class="result-card-spam">
                    <div class="result-title-spam">🚨 Classification: SPAM</div>
                    <p class="result-desc">
                        The model (<strong>{model_name}</strong>) identified patterns commonly associated with
                        unsolicited promotional, prize, or phishing messages.
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f"""
                <div class="result-card-ham">
                    <div class="result-title-ham">✅ Classification: HAM (Legitimate)</div>
                    <p class="result-desc">
                        The model (<strong>{model_name}</strong>) classified this message as normal,
                        non-spam communication.
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )

        if result["supports_probability"]:
            p_col1, p_col2 = st.columns(2)
            p_col1.metric("Spam Probability", f"{result['spam_probability'] * 100:.2f}%")
            p_col2.metric("Ham Probability", f"{result['ham_probability'] * 100:.2f}%")
        else:
            st.info(
                f"ℹ️ **Probability Note:** {result['probability_note']} "
                "Decision margins from LinearSVC are intentionally not converted into fake percentages."
            )

        st.caption(
            "⚠️ Disclaimer: This is an automated Machine Learning prediction based on learned TF-IDF text "
            "patterns from the UCI SMS Spam Collection and is not a 100% guaranteed security verdict."
        )

        with st.expander("View NLP Preprocessed Text"):
            st.code(clean_text(message_text) or "(empty after cleaning)", language="text")


def _detect_message_column(columns: list[str]) -> str:
    """Pick the most likely message column name from a CSV header."""
    lower_map = {col.strip().lower(): col for col in columns}
    for alias in MESSAGE_ALIASES:
        if alias in lower_map:
            return lower_map[alias]
    return columns[0]


def _read_uploaded_csv(uploaded_file: Any) -> pd.DataFrame:
    """Read an uploaded CSV file safely with encoding fallbacks."""
    raw_bytes = uploaded_file.getvalue()
    if not raw_bytes or not raw_bytes.strip():
        raise ValueError("The uploaded CSV file is empty.")

    last_error: Exception | None = None
    for encoding in ("utf-8", "utf-8-sig", "latin-1", "cp1252"):
        try:
            df = pd.read_csv(io.BytesIO(raw_bytes), encoding=encoding)
            if df.empty or len(df.columns) == 0:
                raise ValueError("The uploaded CSV file contains no data rows.")
            return df
        except UnicodeDecodeError as exc:
            last_error = exc
        except pd.errors.EmptyDataError:
            raise ValueError("The uploaded CSV file contains no parseable columns or rows.")
    raise ValueError(f"Could not decode CSV file: {last_error}")


def render_batch_csv(model: Any | None, model_error: str | None) -> None:
    """Render the Batch CSV Detection page."""
    st.title("📂 Batch CSV Spam Detection")
    st.write(
        "Upload a CSV file containing SMS or text messages to classify all rows at once "
        "and export the results."
    )

    if model_error or model is None:
        render_missing_model_notice(model_error or "Model unavailable.")
        return

    sample_csv = (
        "message\n"
        "\"Hey, don't forget our project review tomorrow at 10 AM.\"\n"
        "\"WINNER! Claim your FREE £500 gift voucher now at http://example.com\"\n"
        "\"Can you send me the notes from today's lecture?\"\n"
        "\"URGENT: Call 0800-123-456 now to collect your cash reward!\"\n"
    )
    st.download_button(
        label="Download Sample Input CSV",
        data=sample_csv,
        file_name="sample_messages.csv",
        mime="text/csv",
    )

    uploaded_file = st.file_uploader("Upload CSV file", type=["csv"])
    if uploaded_file is None:
        return

    try:
        df_input = _read_uploaded_csv(uploaded_file)
    except Exception as exc:
        st.error(f"Invalid CSV file: {exc}")
        return

    st.write(f"Loaded **{len(df_input):,}** rows and **{len(df_input.columns)}** columns.")

    detected_col = _detect_message_column(list(df_input.columns))
    selected_col = st.selectbox(
        "Select the column containing messages:",
        options=list(df_input.columns),
        index=list(df_input.columns).index(detected_col),
    )

    if st.button("Run Batch Prediction", type="primary"):
        if selected_col not in df_input.columns:
            st.error("Selected column is missing from the uploaded CSV.")
            return

        try:
            pred_df = predict_batch(df_input[selected_col], model=model)
        except Exception as exc:
            st.error(f"Batch prediction failed: {exc}")
            return

        output_df = df_input.copy()
        output_df["predicted_label"] = pred_df["prediction"]
        if "spam_probability_pct" in pred_df.columns:
            output_df["spam_probability_pct"] = pred_df["spam_probability_pct"]
            output_df["ham_probability_pct"] = pred_df["ham_probability_pct"]

        spam_total = int((pred_df["prediction"] == "SPAM").sum())
        ham_total = int((pred_df["prediction"] == "HAM").sum())
        empty_total = int((pred_df["prediction"] == "EMPTY_INPUT").sum())

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Total Rows", f"{len(output_df):,}")
        m2.metric("Predicted SPAM", f"{spam_total:,}")
        m3.metric("Predicted HAM", f"{ham_total:,}")
        m4.metric("Empty / Skipped", f"{empty_total:,}")

        st.subheader("Prediction Results")
        st.dataframe(output_df, use_container_width=True)

        csv_bytes = output_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Download Predictions as CSV",
            data=csv_bytes,
            file_name="spamshield_predictions.csv",
            mime="text/csv",
            type="primary",
        )


def render_model_analytics(metrics: dict[str, Any] | None, model_error: str | None) -> None:
    """Render the Model Analytics page using actual saved evaluation metrics."""
    st.title("📊 Model Analytics & Evaluation")
    st.write("Actual experimental metrics recorded during training, validation model selection, and test evaluation.")

    if model_error or not metrics:
        render_missing_model_notice(model_error or "Evaluation metrics not found.")
        return

    st.subheader("1. Validation Comparison Across Three Algorithms")
    st.caption(
        "All three pipelines were fit strictly on the 70% training split and compared on the 15% validation split. "
        f"Best model selected by **Validation F1-Score**: `{metrics['selected_model_name']}`."
    )

    val_df = pd.DataFrame(metrics["validation_results"])[
        ["model", "accuracy", "precision", "recall", "f1_score", "macro_f1", "supports_probability"]
    ].copy()
    for col in ["accuracy", "precision", "recall", "f1_score", "macro_f1"]:
        val_df[col] = (val_df[col] * 100).round(2)
    val_df.columns = [
        "Algorithm",
        "Accuracy (%)",
        "Precision (%)",
        "Recall (%)",
        "F1-Score (%)",
        "Macro F1 (%)",
        "Native Probabilities",
    ]
    st.dataframe(val_df, use_container_width=True, hide_index=True)

    st.subheader("2. Final Evaluation on Untouched 15% Test Set")
    test_res = metrics["test_results"]
    t1, t2, t3, t4 = st.columns(4)
    t1.metric("Test Accuracy", f"{test_res['accuracy'] * 100:.2f}%")
    t2.metric("Test Precision (Spam)", f"{test_res['precision'] * 100:.2f}%")
    t3.metric("Test Recall (Spam)", f"{test_res['recall'] * 100:.2f}%")
    t4.metric("Test F1-Score (Spam)", f"{test_res['f1_score'] * 100:.2f}%")

    st.info(metrics["probability_note"])

    col_cm, col_report = st.columns([1, 1.2])

    with col_cm:
        st.markdown("**Test Set Confusion Matrix**")
        cm = test_res["confusion_matrix"]
        labels = [lbl.upper() for lbl in test_res["confusion_matrix_labels"]]
        fig_cm = go.Figure(
            data=go.Heatmap(
                z=cm,
                x=labels,
                y=labels,
                colorscale="Blues",
                text=cm,
                texttemplate="%{text}",
                textfont={"size": 16},
                hovertemplate="Actual %{y}<br>Predicted %{x}<br>Count: %{z}<extra></extra>",
            )
        )
        fig_cm.update_layout(
            xaxis_title="Predicted Class",
            yaxis_title="Actual Class",
            yaxis=dict(autorange="reversed"),
            height=360,
            margin=dict(t=20, b=30, l=20, r=20),
        )
        st.plotly_chart(fig_cm, use_container_width=True)

    with col_report:
        st.markdown("**Per-Class Classification Report**")
        report_dict = test_res["classification_report"]
        report_rows = []
        for key in ["ham", "spam", "macro avg", "weighted avg"]:
            if key in report_dict:
                entry = report_dict[key]
                report_rows.append(
                    {
                        "Class / Average": key.upper(),
                        "Precision": round(entry["precision"], 4),
                        "Recall": round(entry["recall"], 4),
                        "F1-Score": round(entry["f1-score"], 4),
                        "Support": int(entry["support"]),
                    }
                )
        st.dataframe(pd.DataFrame(report_rows), use_container_width=True, hide_index=True)
        st.caption(f"Evaluated once on `{test_res['test_samples']:,}` untouched test messages.")

    st.subheader("3. Saved Report Visualizations")
    img_col1, img_col2 = st.columns(2)
    cm_img = Path(metrics["artifacts"]["confusion_matrix_plot"])
    comp_img = Path(metrics["artifacts"]["model_comparison_plot"])
    if cm_img.exists():
        img_col1.image(str(cm_img), caption="Saved Confusion Matrix Report", use_container_width=True)
    if comp_img.exists():
        img_col2.image(str(comp_img), caption="Saved Validation Comparison Report", use_container_width=True)


def render_about_project() -> None:
    """Render the About Project documentation page."""
    st.title("📘 About SpamShield AI")

    st.markdown(
        """
        ### Project Objective
        **SpamShield AI – Intelligent Spam Detection System** is designed for the 5th-semester
        Machine Learning Lab (**Experiment 3 – Spam Detection Filter**). Its objective is to build a
        reproducible, leakage-free NLP pipeline that distinguishes unwanted **SPAM** messages from
        legitimate **HAM** messages accurately while remaining lightweight enough to run smoothly on
        a 4 GB RAM laptop.

        ### Problem Statement
        SMS and short text channels are frequently abused for phishing links, fake prize claims,
        and unsolicited promotions. Rule-based keyword filters break easily when wording changes,
        whereas supervised Machine Learning models learn statistical word and phrase patterns
        directly from labeled data.

        ### Technologies Used
        - **Python 3** for modular implementation
        - **Pandas & NumPy** for data loading, cleaning, and deduplication
        - **Scikit-learn** for `Pipeline`, `TfidfVectorizer`, `MultinomialNB`, `LogisticRegression`, `LinearSVC`, and metrics
        - **Joblib** for saving and loading the complete preprocessing + classifier pipeline
        - **Streamlit, Plotly & Matplotlib** for the interactive web dashboard and static report charts

        ### NLP Preprocessing & TF-IDF Feature Extraction
        1. **Text Cleaning (`TextCleaner`)**: Lowercases text, normalizes URLs (`url`), email addresses (`email`),
           and currency symbols (`currency`), strips noisy punctuation without merging words, and collapses whitespace.
        2. **TF-IDF (`TfidfVectorizer`)**: Converts cleaned text into numerical feature vectors using
           unigrams and bigrams (`ngram_range=(1, 2)`), `max_features=5000`, `min_df=2`, and `sublinear_tf=True`.
        3. **Zero Data Leakage**: Vectorization is wrapped inside a Scikit-learn `Pipeline` and fitted
           exclusively on training data before transforming validation or test messages.

        ### Machine Learning Algorithms Compared
        - **Multinomial Naive Bayes**: Probabilistic baseline well-suited for discrete/TF-IDF word counts.
        - **Logistic Regression**: Linear discriminative classifier outputting calibrated class probabilities.
        - **Linear SVM (`LinearSVC`)**: Maximum-margin linear classifier effective in high-dimensional sparse TF-IDF spaces.
          *(Note: `LinearSVC` outputs decision margins rather than native probabilities; if probabilities are needed,
          Platt scaling via `CalibratedClassifierCV` should be used instead of treating raw margins as percentages.)*

        ### Project Workflow
        `Raw UCI SMS Dataset` → `Cleaning & Deduplication` → `Stratified 70/15/15 Split` →
        `Train 3 Pipelines on Train Split` → `Select Best Model via Validation F1-Score` →
        `Retrain Winner on Train+Val` → `Single Evaluation on Untouched Test Set` →
        `Save Pipeline (Joblib) & Metrics (JSON)` → `Serve in Streamlit`

        ### Limitations & Future Scope
        - **Dataset Scope**: Trained primarily on English SMS messages (UCI SMS Spam Collection); slang or
          multilingual spam outside that distribution may be harder to detect.
        - **Future Improvements**: Add `CalibratedClassifierCV` when `LinearSVC` wins if probabilities are desired,
          support multilingual tokenization, and add user-feedback active retraining.
        """
    )


def main() -> None:
    """Main Streamlit entrypoint."""
    inject_custom_css()
    model, metrics, model_error = get_model_and_metrics()

    with st.sidebar:
        st.markdown("## 🛡️ SpamShield AI")
        st.caption("Experiment 3 – Spam Detection Filter")

        page = st.radio(
            "Navigation",
            options=[
                "Home Dashboard",
                "Spam Detector",
                "Batch CSV Detection",
                "Model Analytics",
                "About Project",
            ],
            label_visibility="collapsed",
        )

        st.divider()
        if model is not None and metrics is not None:
            st.markdown(
                f"""
                <div class="sidebar-status-ok">
                    <strong>Model Ready</strong><br>
                    Active: {metrics['selected_model_name']}<br>
                    Test F1: {metrics['test_results']['f1_score'] * 100:.2f}%
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                """
                <div class="sidebar-status-warn">
                    <strong>Model Not Trained</strong><br>
                    Run <code>python -m src.train_model</code> to train and generate reports.
                </div>
                """,
                unsafe_allow_html=True,
            )

    if page == "Home Dashboard":
        render_home_dashboard(metrics, model_error)
    elif page == "Spam Detector":
        render_spam_detector(model, metrics, model_error)
    elif page == "Batch CSV Detection":
        render_batch_csv(model, model_error)
    elif page == "Model Analytics":
        render_model_analytics(metrics, model_error)
    elif page == "About Project":
        render_about_project()


if __name__ == "__main__":
    main()
