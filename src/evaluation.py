from pathlib import Path
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
)

from src.preprocessing import DATA_PROCESSED, FIGURES_DIR, LABELS, PROJECT_ROOT, SEED

RESULTS_DIR = PROJECT_ROOT / "results"
METRICS_PATH = RESULTS_DIR / "metrics.csv"
MODELS_DIR = PROJECT_ROOT / "models"

SENTIMENT_NAMES = [LABELS[0], LABELS[1], LABELS[2]]


def load_dataset_splits(dataset_key: str):
    """Đọc 3 tập train/val/test đã chuẩn hóa từ data/processed."""
    key = dataset_key.lower().strip()
    train_df = pd.read_csv(DATA_PROCESSED / f"{key}_train.csv")
    val_df = pd.read_csv(DATA_PROCESSED / f"{key}_val.csv")
    test_df = pd.read_csv(DATA_PROCESSED / f"{key}_test.csv")
    return train_df, val_df, test_df


def compute_classification_metrics(y_true, y_pred) -> dict:
    """Tính các chỉ số phân loại chuẩn của đề tài (tiêu chí chính: macro_f1)."""
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
    }


def compute_regression_metrics(y_true, y_pred, clip_range=(1.0, 5.0)) -> dict:
    """Tính MAE, RMSE, R2 cho bài toán dự đoán số sao (mặc định clip về [1, 5])."""
    preds = np.asarray(y_pred, dtype=float)
    if clip_range is not None:
        preds = np.clip(preds, clip_range[0], clip_range[1])
    mae = mean_absolute_error(y_true, preds)
    rmse = float(np.sqrt(mean_squared_error(y_true, preds)))
    r2 = r2_score(y_true, preds)
    return {
        "mae": float(mae),
        "rmse": rmse,
        "r2": float(r2),
    }


def fit_and_time(estimator, X_train, y_train):
    """Huấn luyện estimator và trả về (estimator, train_time_seconds)."""
    start = time.perf_counter()
    estimator.fit(X_train, y_train)
    elapsed = time.perf_counter() - start
    return estimator, float(elapsed)


def save_metrics_rows(rows: list[dict], path: Path = METRICS_PATH) -> pd.DataFrame:
    """Ghi/cập nhật bảng kết quả thực nghiệm vào results/metrics.csv (không trùng lặp)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    new_df = pd.DataFrame(rows)
    key_cols = ["task", "dataset", "split", "model", "params"]

    if path.exists():
        old_df = pd.read_csv(path)
        combined = pd.concat([old_df, new_df], ignore_index=True)
    else:
        combined = new_df

    for col in key_cols:
        if col not in combined.columns:
            combined[col] = ""
        combined[col] = combined[col].fillna("").astype(str)

    combined = combined.drop_duplicates(subset=key_cols, keep="last").reset_index(drop=True)
    combined.to_csv(path, index=False, encoding="utf-8-sig")
    return combined


def plot_confusion_matrix(y_true, y_pred, title: str, ax=None, save_path: Path = None):
    """Vẽ Confusion Matrix cho 3 lớp cảm xúc (Negative, Neutral, Positive)."""
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2])
    created_fig = False
    if ax is None:
        _, ax = plt.subplots(figsize=(5.5, 4.5))
        created_fig = True

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=SENTIMENT_NAMES,
        yticklabels=SENTIMENT_NAMES,
        cbar=False,
        ax=ax,
    )
    ax.set_title(title)
    ax.set_xlabel("Nhãn dự đoán")
    ax.set_ylabel("Nhãn thực tế")

    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.tight_layout()
        plt.savefig(save_path, dpi=150)

    if created_fig and save_path is None:
        plt.tight_layout()
    return cm


def get_classification_errors(df_split: pd.DataFrame, y_pred, n_samples: int = 25) -> pd.DataFrame:
    """Trích các mẫu phân loại sai trên tập kiểm tra để phân tích lỗi."""
    out = df_split.copy()
    out["pred_sentiment"] = y_pred
    out["true_label"] = out["sentiment"].map(LABELS)
    out["pred_label"] = out["pred_sentiment"].map(LABELS)
    errors = out[out["sentiment"] != out["pred_sentiment"]].copy()
    errors["text_len"] = errors["review_text"].str.split().str.len()
    return errors.head(n_samples)


def get_regression_errors(df_split: pd.DataFrame, y_pred, clip_range=(1.0, 5.0), n_samples: int = 25) -> pd.DataFrame:
    """Trích các mẫu hồi quy có sai số tuyệt đối lớn nhất để phân tích lỗi."""
    preds = np.asarray(y_pred, dtype=float)
    if clip_range is not None:
        preds = np.clip(preds, clip_range[0], clip_range[1])
    out = df_split.copy()
    out["pred_rating"] = np.round(preds, 3)
    out["abs_error"] = np.abs(out["rating"] - out["pred_rating"])
    return out.sort_values("abs_error", ascending=False).head(n_samples)
