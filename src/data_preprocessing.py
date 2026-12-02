"""Data loading, cleaning, and NLP preprocessing utilities for SpamShield AI."""
from __future__ import annotations

import io
import re
import urllib.error
import urllib.request
import zipfile
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

DEFAULT_DATA_PATH = Path("data/spam.csv")

UCI_DATASET_URLS = (
    "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip",
    "https://archive.ics.uci.edu/ml/machine-learning-databases/00228/smsspamcollection.zip",
)

LABEL_ALIASES = ("label", "v1", "class", "category", "target", "spam", "type", "y")
MESSAGE_ALIASES = ("message", "v2", "text", "sms", "content", "email", "body", "x")

_URL_PATTERN = re.compile(r"(https?://\S+|www\.\S+)", flags=re.IGNORECASE)
_EMAIL_PATTERN = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b", flags=re.IGNORECASE)
_CURRENCY_PATTERN = re.compile(r"[£$€₹]")
_NON_ALNUM_PATTERN = re.compile(r"[^a-z0-9\s]")
_WHITESPACE_PATTERN = re.compile(r"\s+")


def clean_text(text: Any) -> str:
    """Clean an SMS message while preserving useful spam signals.

    Steps:
    1. Handle missing/non-string values safely.
    2. Lowercase the message.
    3. Replace URLs, email addresses, and currency symbols with readable tokens.
    4. Replace remaining punctuation with spaces so words stay separated.
    5. Collapse repeated whitespace.
    """
    if text is None or (isinstance(text, float) and np.isnan(text)):
        return ""

    cleaned = str(text).lower()
    cleaned = _URL_PATTERN.sub(" url ", cleaned)
    cleaned = _EMAIL_PATTERN.sub(" email ", cleaned)
    cleaned = _CURRENCY_PATTERN.sub(" currency ", cleaned)
    cleaned = _NON_ALNUM_PATTERN.sub(" ", cleaned)
    cleaned = _WHITESPACE_PATTERN.sub(" ", cleaned).strip()
    return cleaned


class TextCleaner(BaseEstimator, TransformerMixin):
    """Scikit-learn transformer applying `clean_text` to an iterable of texts."""

    def fit(self, X: Iterable[Any], y: Any = None) -> "TextCleaner":
        """Stateless transformer fit method."""
        return self

    def transform(self, X: Iterable[Any]) -> list[str]:
        """Clean each input message into normalized lowercase text."""
        if isinstance(X, pd.DataFrame):
            if X.shape[1] == 0:
                return []
            series = X.iloc[:, 0]
            return [clean_text(item) for item in series.tolist()]
        if isinstance(X, pd.Series):
            return [clean_text(item) for item in X.tolist()]
        if isinstance(X, np.ndarray):
            return [clean_text(item) for item in X.ravel().tolist()]
        return [clean_text(item) for item in X]


def download_uci_dataset(destination: Path = DEFAULT_DATA_PATH, timeout: int = 20) -> Path:
    """Download the UCI SMS Spam Collection dataset and save it as UTF-8 CSV."""
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)

    last_error: Exception | None = None
    for url in UCI_DATASET_URLS:
        try:
            req = urllib.request.Request(
                url,
                headers={"User-Agent": "SpamShield-AI/1.0"},
            )
            with urllib.request.urlopen(req, timeout=timeout) as response:
                archive_bytes = response.read()

            with zipfile.ZipFile(io.BytesIO(archive_bytes)) as archive:
                member_name = next(
                    (
                        name
                        for name in archive.namelist()
                        if Path(name).name.lower() == "smsspamcollection"
                    ),
                    None,
                )
                if member_name is None:
                    raise ValueError("SMSSpamCollection file not found inside UCI zip archive.")
                raw_bytes = archive.read(member_name)

            decoded = _decode_bytes(raw_bytes)
            df = pd.read_csv(
                io.StringIO(decoded),
                sep="\t",
                header=None,
                names=["label", "message"],
                quoting=3,
                dtype=str,
            )
            df.to_csv(destination, index=False, encoding="utf-8")
            return destination
        except (urllib.error.URLError, TimeoutError, zipfile.BadZipFile, ValueError, OSError) as exc:
            last_error = exc

    raise RuntimeError(
        "Unable to download the UCI SMS Spam Collection dataset automatically.\n"
        f"Last error: {last_error}\n\n"
        "Manual setup instructions:\n"
        "1. Download the SMS Spam Collection dataset from UCI "
        "(https://archive.ics.uci.edu/dataset/228/sms+spam+collection) or Kaggle.\n"
        f"2. Place the CSV file at '{destination.as_posix()}' with columns such as "
        "'label,message' or 'v1,v2' (or the tab-separated 'SMSSpamCollection' file)."
    )


def _decode_bytes(raw_bytes: bytes) -> str:
    """Decode raw dataset bytes using common text encodings."""
    for encoding in ("utf-8", "utf-8-sig", "latin-1", "cp1252"):
        try:
            return raw_bytes.decode(encoding)
        except UnicodeDecodeError:
            continue
    return raw_bytes.decode("utf-8", errors="replace")


def _read_csv_with_fallback(path: Path, **kwargs: Any) -> pd.DataFrame:
    """Read a CSV/TSV file trying UTF-8 first, then latin-1/cp1252."""
    last_error: Exception | None = None
    for encoding in ("utf-8", "utf-8-sig", "latin-1", "cp1252"):
        try:
            return pd.read_csv(path, encoding=encoding, dtype=str, **kwargs)
        except UnicodeDecodeError as exc:
            last_error = exc
    raise ValueError(f"Could not decode dataset file '{path}': {last_error}")


def _standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Map supported SMS spam dataset schemas into ['label', 'message']."""
    if df.empty:
        raise ValueError("The dataset file is empty.")

    lower_map = {str(col).strip().lower(): col for col in df.columns}
    label_col = next((lower_map[alias] for alias in LABEL_ALIASES if alias in lower_map), None)
    message_col = next((lower_map[alias] for alias in MESSAGE_ALIASES if alias in lower_map), None)

    if label_col is not None and message_col is not None:
        standardized = df[[label_col, message_col]].copy()
        standardized.columns = ["label", "message"]
        return standardized

    # Handle headerless 2-column files where the first row was read as column names.
    if len(df.columns) >= 2:
        first_col_lower = str(df.columns[0]).strip().lower()
        if first_col_lower in {"ham", "spam", "0", "1"}:
            raise ValueError("HEADERLESS_FILE")
        non_unnamed = [col for col in df.columns if not str(col).startswith("Unnamed:")]
        if len(non_unnamed) == 2:
            standardized = df[non_unnamed].copy()
            standardized.columns = ["label", "message"]
            return standardized

    raise ValueError(
        "Could not identify label and message columns. Expected columns like "
        "'label'/'message', 'v1'/'v2', or 'Category'/'Message'."
    )


def load_raw_dataset(data_path: Path = DEFAULT_DATA_PATH) -> pd.DataFrame:
    """Load the SMS spam dataset from CSV or UCI tab-separated format."""
    data_path = Path(data_path)
    if not data_path.exists():
        # Also check for raw UCI SMSSpamCollection next to spam.csv.
        fallback_tsv = data_path.parent / "SMSSpamCollection"
        if fallback_tsv.exists():
            data_path = fallback_tsv
        else:
            raise FileNotFoundError(
                f"Dataset not found at '{data_path.as_posix()}'. "
                "Run `python -m src.train_model` with internet access to download it, "
                "or place the UCI SMS Spam Collection CSV at data/spam.csv."
            )

    if data_path.name.lower() == "smsspamcollection" or data_path.suffix.lower() in {".tsv", ".txt"}:
        df = _read_csv_with_fallback(
            data_path,
            sep="\t",
            header=None,
            names=["label", "message"],
            quoting=3,
        )
        return df[["label", "message"]]

    df = _read_csv_with_fallback(data_path)
    try:
        return _standardize_columns(df)
    except ValueError as exc:
        if str(exc) != "HEADERLESS_FILE":
            raise
        # Re-read headerless file (CSV or TSV).
        try:
            df_no_header = _read_csv_with_fallback(data_path, header=None)
            if df_no_header.shape[1] < 2:
                df_no_header = _read_csv_with_fallback(data_path, sep="\t", header=None, quoting=3)
        except Exception:
            df_no_header = _read_csv_with_fallback(data_path, sep="\t", header=None, quoting=3)
        if df_no_header.shape[1] < 2:
            raise ValueError("Dataset must contain at least two columns (label and message).")
        standardized = df_no_header.iloc[:, :2].copy()
        standardized.columns = ["label", "message"]
        return standardized


def _normalize_label(value: Any) -> str | None:
    """Normalize supported label variants into 'ham' or 'spam'."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    normalized = str(value).strip().lower()
    if normalized in {"ham", "0", "not spam", "normal", "legit"}:
        return "ham"
    if normalized in {"spam", "1"}:
        return "spam"
    return None


def clean_dataset(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Clean labels/messages, remove duplicates, and compute dataset statistics."""
    raw_rows = int(len(df))
    working = df[["label", "message"]].copy()

    working["label"] = working["label"].map(_normalize_label)
    working["message"] = working["message"].apply(
        lambda val: "" if val is None or (isinstance(val, float) and np.isnan(val)) else str(val).strip()
    )

    valid_mask = working["label"].isin(["ham", "spam"]) & (working["message"].str.len() > 0)
    missing_or_empty_removed = int((~valid_mask).sum())
    working = working.loc[valid_mask].copy()

    before_dedup = len(working)
    working = working.drop_duplicates(subset=["message"], keep="first").reset_index(drop=True)
    duplicates_removed = int(before_dedup - len(working))

    if working.empty:
        raise ValueError("No valid messages remain after cleaning the dataset.")

    total_messages = int(len(working))
    ham_count = int((working["label"] == "ham").sum())
    spam_count = int((working["label"] == "spam").sum())

    char_lengths = working["message"].str.len()
    ham_lengths = char_lengths[working["label"] == "ham"]
    spam_lengths = char_lengths[working["label"] == "spam"]

    stats: dict[str, Any] = {
        "raw_rows": raw_rows,
        "missing_or_empty_removed": missing_or_empty_removed,
        "duplicates_removed": duplicates_removed,
        "total_messages": total_messages,
        "ham_count": ham_count,
        "spam_count": spam_count,
        "ham_percentage": round((ham_count / total_messages) * 100.0, 2),
        "spam_percentage": round((spam_count / total_messages) * 100.0, 2),
        "avg_message_length_chars": round(float(char_lengths.mean()), 2),
        "avg_ham_length_chars": round(float(ham_lengths.mean()), 2) if not ham_lengths.empty else 0.0,
        "avg_spam_length_chars": round(float(spam_lengths.mean()), 2) if not spam_lengths.empty else 0.0,
    }
    return working, stats
