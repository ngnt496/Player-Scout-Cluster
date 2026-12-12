"""Công đoạn 1.2: Phân cụm 2 tầng (Hierarchical K-Means) & xuất Data Contract Artifacts.

Tầng 1: K-Means trên style_matrix (Row-wise Z-score) -> tách các đại nhóm lối chơi nền tảng.
Tầng 2: Bên trong mỗi cụm tầng 1, chuẩn hóa tiếp theo cột (StandardScaler nội cụm)
        rồi chạy K-Means con -> bóc tách sâu thành các playstyle chi tiết.
"""

import argparse
import json
import joblib
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from model_pipeline.config import (
    ATTRS,
    CLUSTERED_DATA_PATH,
    CLUSTER_PROFILES_PATH,
    KMEANS_MODEL_PATH,
    K_RANGE,
    META_COLS,
    MIN_SUBCLUSTER_SIZE,
    RANDOM_STATE,
    SUB_K_RANGE,
)
from model_pipeline.features import build_features

# Nhóm chỉ số đặc trưng để đặt tên lối chơi dựa trên độ lệch nổi trội nội cụm
SUBSTYLE_RULES = [
    ({"sprint_speed", "acceleration", "agility"},
     "Pace & Mobility",
     "Nổi trội hơn mặt bằng nhóm về tốc độ bứt phá và độ linh hoạt"),
    ({"finishing", "positioning", "shot_power", "volleys", "long_shots"},
     "Clinical Finisher",
     "Nổi trội hơn mặt bằng nhóm về chọn vị trí, dứt điểm và lực sút"),
    ({"short_passing", "long_passing", "vision", "ball_control", "composure"},
     "Playmaker / Ball-Playing",
     "Nổi trội hơn mặt bằng nhóm về chuyền bóng, kiểm soát và nhãn quan"),
    ({"dribbling", "agility", "balance", "ball_control", "curve"},
     "Technical Dribbler",
     "Nổi trội hơn mặt bằng nhóm về kỹ thuật rê bóng và xử lý phạm vi hẹp"),
    ({"jumping", "strength", "heading_accuracy", "aggression"},
     "Aerial & Physical",
     "Nổi trội hơn mặt bằng nhóm về thể chất, tranh chấp và không chiến"),
    ({"defensive_awareness", "standing_tackle", "sliding_tackle", "interceptions"},
     "Ball-Winning Stopper",
     "Nổi trội hơn mặt bằng nhóm về đọc tình huống, kèm người và tắc bóng"),
    ({"crossing", "stamina", "curve"},
     "Wide Crosser & Engine",
     "Nổi trội hơn mặt bằng nhóm về thể lực bền bỉ và khả năng tạt cánh"),
]


def evaluate_k(matrix, k_range, random_state=RANDOM_STATE, min_cluster_size=1):
    """Đánh giá Inertia và Silhouette Score cho từng K; bỏ qua K tạo cụm quá nhỏ."""
    results = []
    for k in k_range:
        km = KMeans(n_clusters=k, random_state=random_state, n_init="auto")
        labels = km.fit_predict(matrix)
        counts = np.bincount(labels, minlength=k)
        if counts.min() < min_cluster_size:
            continue
        sil = float(
            silhouette_score(
                matrix,
                labels,
                sample_size=min(5000, len(matrix)),
                random_state=random_state,
            )
        )
        results.append({"k": k, "inertia": float(km.inertia_), "silhouette": sil})
    return results


def _name_subcluster(top_diff_attrs, top_positions):
    """Sinh tên và mô tả dựa trên những chỉ số trội hơn rõ rệt so với cùng nhóm tầng 1."""
    top_set = set(top_diff_attrs[:5])
    best_name, best_desc, best_overlap = "Balanced All-Rounder", "Cân bằng các chỉ số trong nhóm", -1
    for keys, name, desc in SUBSTYLE_RULES:
        overlap = len(top_set & keys)
        if overlap > best_overlap:
            best_overlap = overlap
            best_name, best_desc = name, desc
    pos_tag = "/".join(top_positions[:2]) if top_positions else "Outfield"
    return (
        f"{pos_tag} - {best_name}",
        f"{best_desc} (vị trí phổ biến: {', '.join(top_positions[:3])}; trội nhất: {', '.join(top_diff_attrs[:3])})",
    )


def train_and_export(k1=None, k2=None):
    """Chạy phân cụm 2 tầng K-Means và xuất các artifact Data Contract."""
    df, style_matrix = build_features()

    # --- TẦNG 1: K-Means toàn cục trên Row-wise Z-score ---
    print("[i] TẦNG 1 - Đánh giá số cụm K1:")
    t1_eval = evaluate_k(style_matrix, K_RANGE)
    for r in t1_eval:
        print(f"  K1={r['k']:>2} | Inertia={r['inertia']:>10.1f} | Silhouette={r['silhouette']:.4f}")

    if k1 is None:
        best_t1 = max(t1_eval, key=lambda r: r["silhouette"])
        k1 = best_t1["k"]
        print(f"[i] Tầng 1 chọn K1={k1} (Silhouette={best_t1['silhouette']:.4f})")
    else:
        print(f"[i] Tầng 1 dùng K1={k1} theo tham số chỉ định")

    tier1_model = KMeans(n_clusters=k1, random_state=RANDOM_STATE, n_init="auto")
    tier1_labels = tier1_model.fit_predict(style_matrix)

    # --- TẦNG 2: Chuẩn hóa nội cụm + K-Means con cho từng cụm tầng 1 ---
    global_clusters = np.empty(len(df), dtype="int32")
    cluster_distance = np.empty(len(df), dtype=np.float32)
    tier2_models = {}
    profiles = {}
    label_map = {}
    used_names = {}
    next_cid = 0

    print("\n[i] TẦNG 2 - Phân rã lối chơi chi tiết trong từng cụm tầng 1:")
    for p_id in range(k1):
        mask = tier1_labels == p_id
        sub_idx = np.where(mask)[0]
        sub_matrix = style_matrix[sub_idx]

        # Chuẩn hóa tiếp theo cột bên trong cụm tầng 1
        scaler = StandardScaler()
        sub_scaled = scaler.fit_transform(sub_matrix).astype(np.float32)

        if k2 is None:
            sub_eval = evaluate_k(sub_scaled, SUB_K_RANGE, min_cluster_size=MIN_SUBCLUSTER_SIZE)
            if sub_eval:
                best_sub = max(sub_eval, key=lambda r: r["silhouette"])
                chosen_k2 = best_sub["k"]
                sub_sil = best_sub["silhouette"]
            else:
                chosen_k2 = 2
                sub_sil = 0.0
        else:
            chosen_k2 = k2
            sub_sil = 0.0

        sub_km = KMeans(n_clusters=chosen_k2, random_state=RANDOM_STATE, n_init="auto")
        sub_labels = sub_km.fit_predict(sub_scaled)
        sub_dists = sub_km.transform(sub_scaled)[np.arange(len(sub_idx)), sub_labels].astype(np.float32)

        cid_map = {}
        print(f"  Nhóm Tầng 1 #{p_id} ({len(sub_idx)} cầu thủ) -> tách thành k2={chosen_k2} cụm con (Silhouette nội cụm={sub_sil:.4f}):")
        for s_id in range(chosen_k2):
            local_mask = sub_labels == s_id
            member_rows = sub_idx[local_mask]
            cid = next_cid
            next_cid += 1
            cid_map[s_id] = cid

            global_clusters[member_rows] = cid
            cluster_distance[member_rows] = sub_dists[local_mask]

            # Tâm cụm trong không gian đã chuẩn hóa nội cụm cho biết chỉ số nào trội hơn mặt bằng nhóm
            centroid_diff = sub_km.cluster_centers_[s_id]
            top_diff_idx = np.argsort(centroid_diff)[::-1][:5]
            top_diff_attrs = [ATTRS[i] for i in top_diff_idx]

            sub_df = df.iloc[member_rows].copy()
            sub_df["cluster_distance"] = sub_dists[local_mask]
            top_positions = sub_df["primary_position"].value_counts().head(3).index.tolist()
            base_name, desc = _name_subcluster(top_diff_attrs, top_positions)
            cnt = used_names.get(base_name, 0) + 1
            used_names[base_name] = cnt
            name = base_name if cnt == 1 else f"{base_name} #{cnt}"

            label_map[cid] = name
            sample_players = (
                sub_df.sort_values(["overall", "cluster_distance"], ascending=[False, True])
                .head(5)["name"]
                .tolist()
            )

            profiles[str(cid)] = {
                "name": name,
                "parent_cluster": int(p_id),
                "description": desc,
                "player_count": int(len(member_rows)),
                "top_attributes": top_diff_attrs,
                "top_positions": top_positions,
                "sample_players": sample_players,
            }
            print(f"    - Cụm {cid:>2}: {name:<35} | {len(member_rows):>4} người | trội: {', '.join(top_diff_attrs[:3])} | mẫu: {', '.join(sample_players[:3])}")

        tier2_models[p_id] = {
            "scaler": scaler,
            "kmeans": sub_km,
            "cluster_id_map": cid_map,
        }

    df["style_cluster"] = global_clusters
    df["cluster_distance"] = cluster_distance
    df["style_label"] = df["style_cluster"].map(label_map).astype(str)

    ordered_cols = ["row_idx"] + META_COLS + ATTRS + ["style_cluster", "style_label", "cluster_distance"]
    df = df[ordered_cols]

    CLUSTERED_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    KMEANS_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

    df.to_parquet(CLUSTERED_DATA_PATH, index=False)
    joblib.dump({"tier1": tier1_model, "tier2": tier2_models}, KMEANS_MODEL_PATH)
    with open(CLUSTER_PROFILES_PATH, "w", encoding="utf-8") as f:
        json.dump(profiles, f, ensure_ascii=False, indent=2)

    print(f"\n[✓] Tổng cộng {next_cid} cụm lối chơi chi tiết -> {CLUSTERED_DATA_PATH}")
    print(f"[✓] Đã lưu kmeans_model.joblib (2 tầng) -> {KMEANS_MODEL_PATH}")
    print(f"[✓] Đã lưu cluster_profiles.json -> {CLUSTER_PROFILES_PATH}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train 2-tier Hierarchical K-Means player style clustering")
    parser.add_argument("--k1", type=int, default=None, help="Số cụm tầng 1 (mặc định chọn theo Silhouette trong [6, 12])")
    parser.add_argument("--k2", type=int, default=None, help="Ép số cụm con cố định cho mỗi nhóm tầng 1 (mặc định tự chọn trong [2, 4])")
    args = parser.parse_args()
    train_and_export(k1=args.k1, k2=args.k2)
