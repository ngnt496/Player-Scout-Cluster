"""Công đoạn 1.2: Phân cụm 2 tầng (Hierarchical K-Means) & xuất Data Contract Artifacts.

Tầng 1: K-Means trên style_matrix (Row-wise Z-score) -> tách các đại nhóm lối chơi nền tảng.
Tầng 2: Bên trong mỗi cụm tầng 1, chuẩn hóa tiếp theo cột (StandardScaler nội cụm)
        rồi chạy K-Means con -> bóc tách sâu thành các playstyle chi tiết.
"""

import argparse
import json
import joblib
import matplotlib.pyplot as plt
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.preprocessing import StandardScaler

from model_pipeline.config import (
    ATTRS,
    CLUSTERED_DATA_PATH,
    CLUSTER_PROFILES_PATH,
    K1_EVAL_CHART_PATH,
    K1_MIN_DOMAIN,
    KMEANS_MODEL_PATH,
    K_RANGE,
    META_COLS,
    MIN_SUBCLUSTER_SIZE,
    RANDOM_STATE,
    STABILITY_SEEDS,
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


def evaluate_k(matrix, k_range, random_state=RANDOM_STATE, min_cluster_size=1, full_metrics=False):
    """Đánh giá Inertia, Silhouette (và DB/CH nếu cần) cho từng K; bỏ qua K tạo cụm quá nhỏ."""
    results = []
    prev_inertia = None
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
        inertia = float(km.inertia_)
        drop_pct = ((prev_inertia - inertia) / prev_inertia * 100.0) if prev_inertia else 0.0
        prev_inertia = inertia
        row = {"k": k, "inertia": inertia, "drop_pct": drop_pct, "silhouette": sil, "labels": labels}
        if full_metrics:
            row["davies_bouldin"] = float(davies_bouldin_score(matrix, labels))
            row["calinski_harabasz"] = float(calinski_harabasz_score(matrix, labels))
        results.append(row)
    return results


def plot_k1_evaluation(t1_eval, df, chosen_k1=6, out_path=K1_EVAL_CHART_PATH):
    """Vẽ biểu đồ 3 phần lý giải lựa chọn K1=6: Elbow, Silhouette/DB và so sánh tách vị trí K=5 vs K=6."""
    ks = [r["k"] for r in t1_eval]
    inertias = [r["inertia"] for r in t1_eval]
    drops = [r["drop_pct"] for r in t1_eval]
    sils = [r["silhouette"] for r in t1_eval]
    dbs = [r["davies_bouldin"] for r in t1_eval]

    fig, axes = plt.subplots(1, 3, figsize=(18, 5.2), dpi=150)

    # Panel 1: Elbow (Inertia + % giảm)
    ax1 = axes[0]
    ax1.plot(ks, inertias, "o-", color="#1f77b4", linewidth=2, label="Inertia")
    ax1.axvline(chosen_k1, color="#d62728", linestyle="--", linewidth=1.6, label=f"Chọn K1 = {chosen_k1}")
    ax1.axvspan(2, 4.3, color="#ff9896", alpha=0.18, label="Quá thô (Công/Thủ)")
    ax1.set_title("1. Phương pháp Elbow (Inertia & % Giảm)", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Số cụm Tầng 1 (K1)")
    ax1.set_ylabel("Inertia", color="#1f77b4")
    ax1.set_xticks(ks)
    ax1.grid(alpha=0.25)

    ax1_r = ax1.twinx()
    ax1_r.bar(ks[1:], drops[1:], width=0.45, alpha=0.28, color="#ff7f0e", label="% Giảm Inertia")
    ax1_r.set_ylabel("% Giảm so với K-1", color="#d95f02")
    ax1.legend(loc="upper right", fontsize=8)

    # Panel 2: Silhouette & Davies-Bouldin
    ax2 = axes[1]
    ax2.plot(ks, sils, "s-", color="#2ca02c", linewidth=2, label="Silhouette (cao hơn tốt hơn)")
    ax2.axvline(chosen_k1, color="#d62728", linestyle="--", linewidth=1.6)
    ax2.set_title("2. Chỉ số Toán học (Silhouette & Davies-Bouldin)", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Số cụm Tầng 1 (K1)")
    ax2.set_ylabel("Silhouette Score", color="#2ca02c")
    ax2.set_xticks(ks)
    ax2.grid(alpha=0.25)

    ax2_r = ax2.twinx()
    ax2_r.plot(ks, dbs, "^--", color="#9467bd", linewidth=1.8, label="Davies-Bouldin (thấp hơn tốt hơn)")
    ax2_r.set_ylabel("Davies-Bouldin Index", color="#9467bd")
    lines1, labels1 = ax2.get_legend_handles_labels()
    lines2, labels2 = ax2_r.get_legend_handles_labels()
    ax2.legend(lines1 + lines2, labels1 + labels2, loc="center right", fontsize=8)

    # Panel 3: So sánh thực tế K1=5 vs K1=6 (K=5 gộp chung RB/LB và CM/CDM)
    ax3 = axes[2]
    eval_map = {r["k"]: r["labels"] for r in t1_eval}
    labels_k5 = eval_map[5]
    labels_k6 = eval_map[chosen_k1]

    # Tìm cụm chứa nhiều RB+LB nhất ở K=5 và cụm RB/LB + cụm CM/CDM ở K=6
    def pos_counts(mask, pos_list):
        vc = df.loc[mask, "primary_position"].value_counts()
        return [int(vc.get(p, 0)) for p in pos_list]

    target_pos = ["RB", "LB", "CM", "CDM"]
    c_k5_mixed = int(np.argmax([sum(pos_counts(labels_k5 == c, ["RB", "LB"])) for c in range(5)]))
    c_k6_fb = int(np.argmax([sum(pos_counts(labels_k6 == c, ["RB", "LB"])) for c in range(chosen_k1)]))
    c_k6_cm = int(np.argmax([sum(pos_counts(labels_k6 == c, ["CM"])) for c in range(chosen_k1)]))

    x = np.arange(len(target_pos))
    w = 0.26
    ax3.bar(x - w, pos_counts(labels_k5 == c_k5_mixed, target_pos), width=w, color="#ff7f0e", label=f"K1=5: Cụm #{c_k5_mixed} (bị trộn FB+CM)")
    ax3.bar(x, pos_counts(labels_k6 == c_k6_fb, target_pos), width=w, color="#1f77b4", label=f"K1=6: Cụm #{c_k6_fb} (tách riêng RB/LB)")
    ax3.bar(x + w, pos_counts(labels_k6 == c_k6_cm, target_pos), width=w, color="#2ca02c", label=f"K1=6: Cụm #{c_k6_cm} (tách riêng CM/CDM)")
    ax3.set_title("3. Lý do chọn K1=6 thay vì K1=5 (Tách vị trí)", fontsize=11, fontweight="bold")
    ax3.set_xticks(x)
    ax3.set_xticklabels(target_pos)
    ax3.set_ylabel("Số lượng cầu thủ")
    ax3.grid(axis="y", alpha=0.25)
    ax3.legend(loc="upper right", fontsize=8)

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"[✓] Đã vẽ biểu đồ đánh giá K1 -> {out_path}")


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
    print("[i] TẦNG 1 - Đánh giá toàn diện K1 in [2..12]:")
    t1_eval = evaluate_k(style_matrix, K_RANGE, full_metrics=True)
    for r in t1_eval:
        print(
            f"  K1={r['k']:>2} | Inertia={r['inertia']:>10.1f} (-{r['drop_pct']:>4.1f}%) "
            f"| Sil={r['silhouette']:.4f} | DB={r['davies_bouldin']:.4f} | CH={r['calinski_harabasz']:>7.1f}"
        )

    if k1 is None:
        viable = [r for r in t1_eval if r["k"] >= K1_MIN_DOMAIN]
        best_t1 = max(viable, key=lambda r: r["silhouette"])
        k1 = best_t1["k"]
        print(f"[i] Tầng 1 chọn K1={k1} (điểm Elbow + tách đủ >= {K1_MIN_DOMAIN} nhóm vai trò, Sil={best_t1['silhouette']:.4f})")
    else:
        print(f"[i] Tầng 1 dùng K1={k1} theo tham số chỉ định")

    plot_k1_evaluation(t1_eval, df, chosen_k1=k1)

    tier1_model = KMeans(n_clusters=k1, random_state=RANDOM_STATE, n_init="auto")
    tier1_labels = tier1_model.fit_predict(style_matrix)
    aris = [
        adjusted_rand_score(tier1_labels, KMeans(n_clusters=k1, random_state=s, n_init="auto").fit_predict(style_matrix))
        for s in STABILITY_SEEDS
    ]
    print(f"[i] Độ ổn định Tầng 1 (ARI qua {len(STABILITY_SEEDS)} seeds): mean={np.mean(aris):.4f} (min={np.min(aris):.4f})")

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
            style_centroid = style_matrix[member_rows].mean(axis=0)
            cluster_distance[member_rows] = np.linalg.norm(
                style_matrix[member_rows] - style_centroid, axis=1
            ).astype(np.float32)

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
