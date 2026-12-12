"""Validated, in-memory artifact access; no model deserialization or training."""

from __future__ import annotations

import json
import unicodedata
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from system_app.schema import (
    ARTIFACT_FILES,
    FEATURE_COLUMNS,
    GENDERS,
    INTEGER_COLUMNS,
    POSITIONS,
    REQUIRED_COLUMNS,
    TEXT_COLUMNS,
)


class DataContractError(ValueError):
    """A model bundle cannot be consumed without violating the shared contract."""


_SPECIAL_CHAR_MAP = str.maketrans(
    {"ø": "o", "ð": "d", "đ": "d", "ł": "l", "ß": "ss", "æ": "ae"}
)


def normalize_text(value: str) -> str:
    value = unicodedata.normalize("NFKD", value.casefold().translate(_SPECIAL_CHAR_MAP))
    return "".join(char for char in value if not unicodedata.combining(char))


def artifact_signature(root: str | Path) -> tuple:
    """Cheap cache key: changes to any bundle file trigger a fresh validated load."""
    root = Path(root).resolve()
    signature = []
    for relative in ARTIFACT_FILES:
        file = root / relative
        stat = file.stat() if file.is_file() else None
        signature.append((relative, stat.st_mtime_ns, stat.st_size) if stat else (relative,))
    return tuple(signature)


def read_json(path: Path) -> dict:
    try:
        value = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError) as exc:
        raise DataContractError(f"Không đọc được JSON {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise DataContractError(f"{path.name} phải là một JSON object.")
    return value


class PlayerRepository:
    """All internal rows are sorted by row_idx, exactly matching matrix row order.

    DataFrame access returns copies; internal vectors are read-only. A repository
    can therefore be shared by Streamlit sessions without mutating query state.
    """

    def __init__(
        self,
        players: pd.DataFrame,
        style_matrix: np.ndarray,
        cluster_profiles: dict[str, dict],
        style_config: dict | None = None,
        *,
        is_demo: bool = False,
    ) -> None:
        frame = players.copy(deep=True)
        missing = sorted(set(REQUIRED_COLUMNS) - set(frame.columns))
        if missing:
            raise DataContractError(f"Thiếu cột bắt buộc: {', '.join(missing)}")
        if frame.empty:
            raise DataContractError("Bảng cầu thủ không được rỗng.")
        if not frame.columns.is_unique:
            raise DataContractError("Tên cột phải duy nhất.")
        for column in INTEGER_COLUMNS:
            values = frame[column]
            if not pd.api.types.is_integer_dtype(values.dtype) or values.isna().any():
                raise DataContractError(f"{column} phải có kiểu số nguyên và không chứa NaN.")
        frame = frame.sort_values("row_idx", kind="stable").reset_index(drop=True)
        if not np.array_equal(frame["row_idx"].to_numpy(), np.arange(len(frame))):
            raise DataContractError("row_idx phải duy nhất, liên tục từ 0 đến N - 1.")
        for column in TEXT_COLUMNS:
            if (
                frame[column].isna().any()
                or not frame[column].map(lambda value: isinstance(value, str)).all()
            ):
                raise DataContractError(f"{column} phải là chuỗi, không chứa null.")
            if column != "photo_url" and frame[column].str.strip().eq("").any():
                raise DataContractError(f"{column} không được để trống.")
        if frame["player_id"].duplicated().any():
            raise DataContractError("player_id phải duy nhất.")
        position_sets = frame["positions"].str.split().map(frozenset)
        if position_sets.map(lambda values: "GK" in values).any():
            raise DataContractError("Data Contract chỉ chấp nhận cầu thủ ngoài sân, không có GK.")
        if position_sets.map(lambda values: not values or not values <= set(POSITIONS)).any():
            raise DataContractError("positions chứa mã vị trí không hợp lệ.")
        if any(
            primary not in positions
            for primary, positions in zip(frame["primary_position"], position_sets, strict=True)
        ):
            raise DataContractError("primary_position phải xuất hiện trong positions.")
        if not frame["gender"].isin(GENDERS).all():
            raise DataContractError(f"gender chỉ nhận: {GENDERS}.")
        for column, low, high in (
            ("age", 1, 100),
            ("overall", 0, 100),
            *((feature, 0, 100) for feature in FEATURE_COLUMNS),
        ):
            if not frame[column].between(low, high).all():
                raise DataContractError(f"{column} phải nằm trong [{low}, {high}].")
        distances = frame["cluster_distance"]
        if (
            not pd.api.types.is_numeric_dtype(distances.dtype)
            or not np.isfinite(distances.to_numpy(dtype=float)).all()
            or (distances < 0).any()
        ):
            raise DataContractError("cluster_distance phải hữu hạn và không âm.")
        cluster_ids = sorted(frame["style_cluster"].unique().tolist())
        if cluster_ids != list(range(len(cluster_ids))):
            raise DataContractError("style_cluster phải liên tục từ 0 đến K - 1.")
        self._validate_profiles(cluster_profiles, frame, cluster_ids)
        epsilon = self._validate_config(style_config)
        if not isinstance(style_matrix, np.ndarray) or style_matrix.dtype != np.float32:
            raise DataContractError("style_matrix.npy phải có dtype float32.")
        if style_matrix.shape != (len(frame), len(FEATURE_COLUMNS)):
            raise DataContractError(
                f"style_matrix phải có shape ({len(frame)}, 29), nhận {style_matrix.shape}."
            )
        if not np.isfinite(style_matrix).all():
            raise DataContractError("style_matrix chứa NaN hoặc Infinity.")
        raw = frame[list(FEATURE_COLUMNS)].to_numpy(dtype=np.float64)
        expected = (raw - raw.mean(axis=1, keepdims=True)) / (
            raw.std(axis=1, keepdims=True, ddof=0) + epsilon
        )
        if not np.allclose(style_matrix, expected, atol=2e-4, rtol=2e-4):
            raise DataContractError(
                "style_matrix không khớp row_idx / thứ tự 29 feature / row-wise Z-score "
                "(ddof=0). Hãy xuất lại cùng một bundle từ Team Model."
            )
        for column in INTEGER_COLUMNS:
            frame[column] = frame[column].astype("int64" if column == "row_idx" else "int32")
        frame["cluster_distance"] = frame["cluster_distance"].astype("float32")
        self._players = frame
        self._matrix = np.array(style_matrix, dtype=np.float32, order="C", copy=True)
        self._matrix.setflags(write=False)
        self._profiles = json.loads(json.dumps(cluster_profiles))
        self._id_to_row = dict(zip(frame["player_id"], frame.index, strict=True))
        self.is_demo = is_demo or all(
            profile["name"].startswith("DEMO ·") for profile in cluster_profiles.values()
        )
        self._search_text = (frame["name"] + " " + frame["player_id"] + " " + frame["team"]).map(
            normalize_text
        )
        self._position_masks = {
            position: position_sets.map(lambda values, p=position: p in values).to_numpy()
            for position in POSITIONS
        }
        self._category_codes = {}
        self._category_lookup = {}
        for column in ("gender", "team", "league", "nationality"):
            codes, categories = pd.factorize(frame[column], sort=True)
            codes.setflags(write=False)
            self._category_codes[column] = codes
            self._category_lookup[column] = {value: index for index, value in enumerate(categories)}
        self._options = {
            column: sorted(frame[column].unique().tolist())
            for column in ("gender", "team", "league", "nationality")
        }
        self._options["positions"] = [p for p in POSITIONS if self._position_masks[p].any()]
        self._search_order = frame.sort_values(
            ["overall", "name", "player_id"], ascending=[False, True, True], kind="stable"
        ).index.to_numpy()

    @staticmethod
    def _validate_config(config: dict | None) -> float:
        if config is None:
            return 1e-8
        if not isinstance(config, dict) or config.get("feature_columns") != list(FEATURE_COLUMNS):
            raise DataContractError("style_config.feature_columns phải đúng thứ tự 29 chỉ số.")
        norm = config.get("normalization", {})
        if not isinstance(norm, dict) or norm.get("method") != "row_zscore":
            raise DataContractError("style_config.normalization.method phải là row_zscore.")
        epsilon = norm.get("epsilon", 1e-8)
        if (
            isinstance(epsilon, bool)
            or not isinstance(epsilon, (int, float))
            or not np.isfinite(epsilon)
            or epsilon <= 0
            or norm.get("ddof", 0) != 0
        ):
            raise DataContractError("Chuẩn hóa cần epsilon > 0 hữu hạn và ddof=0.")
        return float(epsilon)

    @staticmethod
    def _validate_profiles(profiles: dict, frame: pd.DataFrame, cluster_ids: list) -> None:
        if not isinstance(profiles, dict) or set(profiles) != {str(i) for i in cluster_ids}:
            raise DataContractError("cluster_profiles phải mô tả đúng tất cả style_cluster.")
        for cluster_id in cluster_ids:
            profile = profiles[str(cluster_id)]
            if not isinstance(profile, dict):
                raise DataContractError(f"Profile cụm {cluster_id} phải là JSON object.")
            if any(
                not isinstance(profile.get(key), str) or not profile[key].strip()
                for key in ("name", "description")
            ):
                raise DataContractError(f"Cụm {cluster_id} cần name và description.")
            members = frame.loc[frame["style_cluster"] == cluster_id]
            count = profile.get("player_count")
            if type(count) is not int or count != len(members):
                raise DataContractError(f"player_count của cụm {cluster_id} không khớp dữ liệu.")
            if not members["style_label"].eq(profile["name"]).all():
                raise DataContractError(
                    f"style_label của cụm {cluster_id} không khớp profile.name."
                )
            attributes = profile.get("top_attributes")
            if (
                not isinstance(attributes, list)
                or not attributes
                or not all(isinstance(a, str) and a in FEATURE_COLUMNS for a in attributes)
                or len(set(attributes)) != len(attributes)
            ):
                raise DataContractError(f"top_attributes của cụm {cluster_id} không hợp lệ.")

    @classmethod
    def load(cls, root: str | Path) -> PlayerRepository:
        root = Path(root).resolve()
        missing = [relative for relative in ARTIFACT_FILES[:3] if not (root / relative).is_file()]
        if missing:
            raise DataContractError(
                "Thiếu artifact từ Team Model:\n"
                + "\n".join(missing)
                + "\nChọn chế độ Demo để kiểm tra UI trong khi chờ model."
            )
        try:
            players = pd.read_parquet(root / ARTIFACT_FILES[0])
            matrix = np.load(root / ARTIFACT_FILES[1], allow_pickle=False)
        except (OSError, ValueError, TypeError, EOFError) as exc:
            raise DataContractError(f"Không đọc được artifact: {exc}") from exc
        config_file = root / "artifacts/style_config.json"
        info_file = root / "bundle_info.json"
        info = read_json(info_file) if info_file.is_file() else {}
        return cls(
            players,
            matrix,
            read_json(root / ARTIFACT_FILES[2]),
            read_json(config_file) if config_file.is_file() else None,
            is_demo=info.get("kind") == "demo",
        )

    @property
    def players(self) -> pd.DataFrame:
        return self._players.copy(deep=True)

    def __len__(self) -> int:
        return len(self._players)

    @property
    def cluster_count(self) -> int:
        return len(self._profiles)

    def row_for_id(self, player_id: str) -> int:
        if not isinstance(player_id, str):
            raise ValueError("target_player_id phải là str.")
        try:
            return self._id_to_row[player_id]
        except KeyError as exc:
            raise ValueError(f"Không tìm thấy player_id: {player_id}") from exc

    def get_player(self, player_id: str) -> dict[str, Any]:
        return self._players.iloc[self.row_for_id(player_id)].to_dict()

    def cluster_profile(self, cluster_id: int) -> dict:
        return json.loads(json.dumps(self._profiles[str(cluster_id)]))

    def filter_options(self) -> dict[str, list[str]]:
        return {key: values.copy() for key, values in self._options.items()}

    def bounds(self, column: str) -> tuple[int, int]:
        values = self._players[column]
        return int(values.min()), int(values.max())

    def search(self, query: str = "", limit: int = 50) -> list[dict]:
        """Literal, accent-insensitive AND search, independent of result filters."""
        if not isinstance(query, str) or type(limit) is not int or limit < 1:
            raise ValueError("query phải là chuỗi và limit phải là số nguyên dương.")
        mask = np.ones(len(self), dtype=bool)
        for token in normalize_text(query).split():
            mask &= self._search_text.str.contains(token, regex=False).to_numpy()
        rows = self._search_order[mask[self._search_order]][:limit]
        columns = ["player_id", "name", "team", "overall", "primary_position"]
        return self._players.iloc[rows][columns].to_dict(orient="records")
