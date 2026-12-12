"""Công đoạn 1.1: Trích xuất đặc trưng lối chơi (Row-wise Z-score Normalization)."""

import json
import numpy as np
import pandas as pd

from model_pipeline.config import (
    ATTRS,
    CLEAN_DATA_PATH,
    EPS,
    STYLE_CONFIG_PATH,
    STYLE_MATRIX_PATH,
)


def load_clean_players(input_path=CLEAN_DATA_PATH):
    """Đọc dữ liệu sạch, đảm bảo không còn GK/NaN và đặt lại row_idx 0..N-1."""
    df = pd.read_csv(input_path, dtype={"player_id": str})
    df = df.drop_duplicates(subset="player_id")
    df = df[~df["positions"].fillna("").str.split().apply(lambda p: "GK" in p)]
    df[ATTRS] = df[ATTRS].apply(pd.to_numeric, errors="coerce")
    df = df.dropna(subset=ATTRS).reset_index(drop=True)
    df[ATTRS] = df[ATTRS].astype("int32")
    df["age"] = pd.to_numeric(df["age"], errors="coerce").fillna(0).astype("int32")
    df["overall"] = pd.to_numeric(df["overall"], errors="coerce").fillna(0).astype("int32")
    for col, default in (("team", "Free Agent"), ("league", "Unknown"), ("nationality", "Unknown")):
        df[col] = df[col].fillna("").astype(str).str.strip().replace("", default)
    df["photo_url"] = df["photo_url"].fillna("").astype(str).str.strip()
    df["row_idx"] = np.arange(len(df), dtype="int64")
    return df


def compute_row_zscore(df, attrs=ATTRS, eps=EPS):
    """Chuẩn hóa Z-score theo từng hàng (từng cầu thủ) để nắm bắt khuôn dạng kỹ năng."""
    x = df[attrs].to_numpy(dtype=np.float32)
    mu = x.mean(axis=1, keepdims=True)
    sigma = x.std(axis=1, keepdims=True)
    z = (x - mu) / (sigma + np.float32(eps))
    return z.astype(np.float32)


def build_features(
    input_path=CLEAN_DATA_PATH,
    matrix_path=STYLE_MATRIX_PATH,
    config_path=STYLE_CONFIG_PATH,
):
    """Tạo và lưu style_matrix.npy cùng style_config.json."""
    df = load_clean_players(input_path)
    style_matrix = compute_row_zscore(df)

    matrix_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.parent.mkdir(parents=True, exist_ok=True)

    np.save(matrix_path, style_matrix)
    config = {
        "feature_columns": ATTRS,
        "normalization": {
            "method": "row_zscore",
            "epsilon": EPS,
            "ddof": 0,
        },
        "n_players": int(len(df)),
        "n_features": int(len(ATTRS)),
    }
    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False, indent=2)

    print(f"[✓] Đã lưu style_matrix.npy {style_matrix.shape} -> {matrix_path}")
    print(f"[✓] Đã lưu style_config.json -> {config_path}")
    return df, style_matrix


if __name__ == "__main__":
    build_features()
