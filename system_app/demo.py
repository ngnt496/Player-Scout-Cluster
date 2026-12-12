"""Explicit demo fixtures only. Position groups below are NOT K-Means clusters."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from system_app.repository import PlayerRepository
from system_app.schema import FEATURE_COLUMNS, GENDERS, INTEGER_COLUMNS

DEMO_ROLES = (
    ("Tiền đạo", "ST CF LF RF", ("finishing", "positioning", "shot_power", "volleys")),
    ("Tấn công biên", "LW RW LM RM", ("dribbling", "acceleration", "sprint_speed", "crossing")),
    ("Kiến thiết", "CAM CM", ("short_passing", "long_passing", "vision", "ball_control")),
    ("Tiền vệ trụ", "CDM", ("interceptions", "stamina", "short_passing", "standing_tackle")),
    ("Hậu vệ biên", "LB RB LWB RWB", ("crossing", "sprint_speed", "stamina", "sliding_tackle")),
    (
        "Trung vệ",
        "CB SW",
        ("defensive_awareness", "standing_tackle", "strength", "heading_accuracy"),
    ),
)


def synthetic_players(size: int = 180) -> pd.DataFrame:
    """Deterministic, visibly fictional fallback so a fresh checkout runs offline."""
    if size < len(DEMO_ROLES):
        raise ValueError("Demo cần ít nhất 6 cầu thủ.")
    rng = np.random.default_rng(496)
    records = []
    for index in range(size):
        role_index = index % len(DEMO_ROLES)
        _, positions, strengths = DEMO_ROLES[role_index]
        overall = int(rng.integers(55, 92))
        values = rng.normal(overall - 12, 9, len(FEATURE_COLUMNS))
        for feature in strengths:
            values[FEATURE_COLUMNS.index(feature)] += 20
        values = np.clip(np.rint(values), 10, 99).astype(int)
        position_list = positions.split()
        primary = position_list[index // len(DEMO_ROLES) % len(position_list)]
        records.append(
            {
                "player_id": f"demo-{index:04d}",
                "name": f"Cầu thủ Demo {index + 1:03d}",
                "positions": " ".join(dict.fromkeys([primary, *position_list[:2]])),
                "primary_position": primary,
                "age": int(rng.integers(18, 39)),
                "overall": overall,
                "gender": GENDERS[(index // 6) % 2],
                "nationality": ("Vietnam", "Spain", "France", "England")[(index // 3) % 4],
                "league": f"Demo League {index % 3 + 1}",
                "team": f"Demo FC {index % 9 + 1}",
                "photo_url": "",
                **dict(zip(FEATURE_COLUMNS, values.tolist(), strict=True)),
            }
        )
    return pd.DataFrame(records)


def build_demo_repository(source: str | Path | None = None, size: int = 180) -> PlayerRepository:
    if source is None:
        frame = synthetic_players(size)
    else:
        frame = pd.read_csv(source, dtype={"player_id": str})
        # Keep unknown metadata visible; never discard players with no EA club.
        for column, fallback in (
            ("team", "Không rõ CLB"),
            ("league", "Không rõ giải đấu"),
            ("nationality", "Không rõ quốc tịch"),
            ("photo_url", ""),
        ):
            frame[column] = frame[column].fillna(fallback)
    frame = frame.reset_index(drop=True)
    frame["row_idx"] = np.arange(len(frame), dtype=np.int64)
    raw = frame[list(FEATURE_COLUMNS)].to_numpy(dtype=np.float64)
    matrix = (
        (raw - raw.mean(axis=1, keepdims=True)) / (raw.std(axis=1, keepdims=True) + 1e-8)
    ).astype(np.float32)
    role_by_position = {
        position: index
        for index, (_, positions, _) in enumerate(DEMO_ROLES)
        for position in positions.split()
    }
    role_ids = frame["primary_position"].map(role_by_position)
    if role_ids.isna().any():
        raise ValueError("CSV chứa vị trí chưa được hỗ trợ trong demo.")
    # Remap only roles that exist in this CSV to consecutive cluster IDs.
    present = sorted(role_ids.unique())
    remap = {original: index for index, original in enumerate(present)}
    frame["style_cluster"] = role_ids.map(remap).astype(np.int32)
    frame["style_label"] = ""
    frame["cluster_distance"] = np.float32(0)
    profiles = {}
    for original, cluster_id in remap.items():
        role, _, strengths = DEMO_ROLES[original]
        mask = frame["style_cluster"].to_numpy() == cluster_id
        label = f"DEMO · {role}"
        frame.loc[mask, "style_label"] = label
        frame.loc[mask, "cluster_distance"] = np.linalg.norm(
            matrix[mask] - matrix[mask].mean(axis=0), axis=1
        ).astype(np.float32)
        profiles[str(cluster_id)] = {
            "name": label,
            "description": "Nhóm tạm theo vị trí chính để kiểm tra system; "
            "chưa phải kết quả huấn luyện K-Means.",
            "player_count": int(mask.sum()),
            "top_attributes": list(strengths),
        }
    for column in INTEGER_COLUMNS:
        frame[column] = frame[column].astype("int64" if column == "row_idx" else "int32")
    return PlayerRepository(frame, matrix, profiles, is_demo=True)


def write_demo_bundle(repo: PlayerRepository, output: Path, source: str) -> None:
    paths = (output / "data", output / "artifacts")
    if any(
        (output / file).exists()
        for file in (
            "data/players_clustered.parquet",
            "data/style_matrix.npy",
            "artifacts/cluster_profiles.json",
        )
    ):
        raise FileExistsError(f"Bundle đã tồn tại ở {output}; chọn output-dir mới.")
    for path in paths:
        path.mkdir(parents=True, exist_ok=True)
    repo.players.to_parquet(paths[0] / "players_clustered.parquet", index=False)
    np.save(paths[0] / "style_matrix.npy", repo._matrix, allow_pickle=False)
    config = {
        "contract_version": "1.0",
        "feature_columns": list(FEATURE_COLUMNS),
        "normalization": {"method": "row_zscore", "ddof": 0, "epsilon": 1e-8},
    }
    for path, value in (
        (paths[1] / "cluster_profiles.json", repo._profiles),
        (paths[1] / "style_config.json", config),
        (
            output / "bundle_info.json",
            {
                "kind": "demo",
                "source": source,
                "players": len(repo),
                "clustering": "primary-position groups; no K-Means was trained",
            },
        ),
    ):
        path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, help="CSV sạch từ repo; mặc định là dữ liệu giả lập")
    parser.add_argument("--output-dir", type=Path, default=Path(".demo"))
    args = parser.parse_args()
    repo = build_demo_repository(args.source)
    write_demo_bundle(repo, args.output_dir, str(args.source or "synthetic"))
    print(f"DEMO: {len(repo):,} players -> {args.output_dir.resolve()}")
    print("Groups are temporary position labels, NOT trained K-Means predictions.")


if __name__ == "__main__":
    main()
