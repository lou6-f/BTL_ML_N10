import html
import re
import sys
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_RAW = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"
FIGURES_DIR = PROJECT_ROOT / "results" / "figures"

SEED = 42
SAMPLE_SIZE = 10000
LABELS = {0: "Negative", 1: "Neutral", 2: "Positive"}


def clean_text(text):
    if not isinstance(text, str):
        return ""
    text = html.unescape(text)                                # giải mã &amp;, &#39;...
    text = re.sub(r"<[^>]+>", " ", text)                      # bỏ thẻ HTML như <br />
    text = text.replace("’", "'").replace("‘", "'")           # chuẩn dấu nháy đơn
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)        # bỏ đường link
    text = re.sub(r"[\w.+-]+@[\w-]+\.[\w.-]+", " ", text)     # bỏ email

    # Mở rộng từ phủ định viết tắt để TF-IDF bigram bắt được các cụm như not good, not worth
    text = re.sub(r"\bwon't\b", "will not", text, flags=re.IGNORECASE)
    text = re.sub(r"\bcan't\b", "cannot", text, flags=re.IGNORECASE)
    text = re.sub(r"n't\b", " not", text, flags=re.IGNORECASE)
    text = re.sub(r"\s+", " ", text).strip()                  # gộp khoảng trắng thừa
    return text


def rating_to_sentiment(rating):
    if rating <= 2:
        return 0   # Negative
    elif rating == 3:
        return 1   # Neutral
    else:
        return 2   # Positive


def process_dataset(df, text_col, rating_col, dataset_name, sample_size=SAMPLE_SIZE):
    n0 = len(df)

    # Bỏ dòng thiếu nội dung hoặc thiếu/sai số sao
    df = df.dropna(subset=[text_col, rating_col]).copy()
    df["rating"] = pd.to_numeric(df[rating_col], errors="coerce")
    df = df[df["rating"].between(1, 5)]

    df["review_text"] = df[text_col].apply(clean_text)

    # Bỏ câu rỗng, không có chữ cái, quá ngắn và bỏ câu trùng lặp
    df = df[df["review_text"].str.contains(r"[a-zA-Z]", regex=True)]
    df = df[df["review_text"].str.len() >= 2]
    df["key"] = df["review_text"].str.lower().str.replace(r"[^\w\s]", "", regex=True).str.strip()
    df = df.drop_duplicates(subset=["key"])

    # Chuẩn hóa 4 cột chung cho cả 2 dataset
    df["rating"] = df["rating"].round().astype(int)
    df["sentiment"] = df["rating"].apply(rating_to_sentiment)
    df["dataset"] = dataset_name
    df = df[["review_text", "rating", "sentiment", "dataset"]].reset_index(drop=True)

    # Lấy mẫu phân tầng theo số sao xuống 10.000 dòng
    if sample_size and len(df) > sample_size:
        df, _ = train_test_split(df, train_size=sample_size, random_state=SEED, stratify=df["rating"])
        df = df.reset_index(drop=True)
    print(f"[{dataset_name}] Ban đầu: {n0:,} -> Sau làm sạch & lấy mẫu: {len(df):,}")
    print(df["sentiment"].map(LABELS).value_counts().to_string())
    return df


def split_data(df):
    # lấy 70% làm Train
    train_df, val_test = train_test_split(df, train_size=0.7, random_state=SEED, stratify=df["rating"])

    # chia 30% còn lại thành 15% Val và 15% Test
    val_df, test_df = train_test_split(val_test, test_size=0.5, random_state=SEED, stratify=val_test["rating"])

    train_df = train_df.reset_index(drop=True)
    val_df = val_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)
    return train_df, val_df, test_df


def make_tfidf():
    return TfidfVectorizer(
        max_features=10000,
        ngram_range=(1, 2),
        min_df=2,
        sublinear_tf=True,
    )


def main():
    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    parts = []
    
    amazon_path = DATA_RAW / "All_Beauty.jsonl"
    if amazon_path.exists():
        amazon_raw = pd.read_json(amazon_path, lines=True)
        amazon = process_dataset(amazon_raw, "text", "rating", "Amazon")
        amazon.to_csv(DATA_PROCESSED / "amazon_clean.csv", index=False, encoding="utf-8-sig")
        train, val, test = split_data(amazon)
        train.to_csv(DATA_PROCESSED / "amazon_train.csv", index=False, encoding="utf-8-sig")
        val.to_csv(DATA_PROCESSED / "amazon_val.csv", index=False, encoding="utf-8-sig")
        test.to_csv(DATA_PROCESSED / "amazon_test.csv", index=False, encoding="utf-8-sig")
        parts.append(amazon)

    clothing_path = DATA_RAW / "Womens_Clothing_E-Commerce_Reviews.csv"
    if clothing_path.exists():
        clothing_raw = pd.read_csv(clothing_path)
        clothing = process_dataset(clothing_raw, "Review Text", "Rating", "Clothing")
        clothing.to_csv(DATA_PROCESSED / "clothing_clean.csv", index=False, encoding="utf-8-sig")
        train, val, test = split_data(clothing)
        train.to_csv(DATA_PROCESSED / "clothing_train.csv", index=False, encoding="utf-8-sig")
        val.to_csv(DATA_PROCESSED / "clothing_val.csv", index=False, encoding="utf-8-sig")
        test.to_csv(DATA_PROCESSED / "clothing_test.csv", index=False, encoding="utf-8-sig")
        parts.append(clothing)

    if len(parts) == 2:
        combined = pd.concat(parts, ignore_index=True)
        combined.to_csv(DATA_PROCESSED / "combined_clean.csv", index=False, encoding="utf-8-sig")
        print(f"Đã lưu data/processed/combined_clean.csv ({len(combined):,} dòng)")

if __name__ == "__main__":
    main()
