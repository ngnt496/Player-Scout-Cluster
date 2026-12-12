"""Stateless, vectorized filtering and ranking using the agreed scoring formula."""

from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Any

import numpy as np

from system_app.repository import PlayerRepository


@dataclass(frozen=True)
class PlayerFilters:
    positions: tuple[str, ...] | None = None
    min_age: int | None = None
    max_age: int | None = None
    min_overall: int | None = None
    max_overall: int | None = None
    genders: tuple[str, ...] | None = None
    teams: tuple[str, ...] | None = None
    leagues: tuple[str, ...] | None = None
    nationalities: tuple[str, ...] | None = None
    same_cluster_only: bool = True

    def __post_init__(self) -> None:
        for low, high in (("min_age", "max_age"), ("min_overall", "max_overall")):
            minimum, maximum = getattr(self, low), getattr(self, high)
            for key, value in ((low, minimum), (high, maximum)):
                if value is not None and (type(value) is not int or not 0 <= value <= 100):
                    raise ValueError(f"{key} phải là số nguyên trong [0, 100] hoặc None.")
            if minimum is not None and maximum is not None and minimum > maximum:
                raise ValueError(f"{low} không được lớn hơn {high}.")
        if type(self.same_cluster_only) is not bool:
            raise ValueError("same_cluster_only phải là bool.")
        for name in ("positions", "genders", "teams", "leagues", "nationalities"):
            values = getattr(self, name)
            if values is not None:
                if not isinstance(values, (list, tuple)) or not all(
                    isinstance(value, str) and value.strip() for value in values
                ):
                    raise ValueError(f"{name} phải là list/tuple chuỗi hoặc None.")
                object.__setattr__(self, name, tuple(dict.fromkeys(values)))

    @classmethod
    def from_dict(cls, values: dict[str, Any] | None) -> PlayerFilters:
        if values is None:
            return cls()
        if not isinstance(values, dict):
            raise ValueError("filters phải là dict, PlayerFilters hoặc None.")
        unknown = set(values) - {field.name for field in fields(cls)}
        if unknown:
            raise ValueError(f"Bộ lọc không được hỗ trợ: {', '.join(sorted(unknown))}")
        return cls(**values)


class PlayerMatcher:
    def __init__(self, repository: PlayerRepository) -> None:
        self.repository = repository

    def match(
        self,
        target_player_id: str,
        top_n: int = 10,
        filters: PlayerFilters | dict | None = None,
        overall_weight: float = 0.2,
    ) -> dict[str, Any]:
        if type(top_n) is not int or top_n < 1:
            raise ValueError("top_n phải là số nguyên dương.")
        if (
            isinstance(overall_weight, bool)
            or not isinstance(overall_weight, (int, float))
            or not np.isfinite(overall_weight)
            or not 0 <= overall_weight <= 1
        ):
            raise ValueError("overall_weight phải là số hữu hạn trong [0, 1].")
        active = filters if isinstance(filters, PlayerFilters) else PlayerFilters.from_dict(filters)
        repo = self.repository
        frame = repo._players
        target_row = repo.row_for_id(target_player_id)
        target = frame.iloc[target_row]
        mask = np.ones(len(repo), dtype=bool)
        mask[target_row] = False
        if active.same_cluster_only:
            mask &= frame["style_cluster"].to_numpy() == target["style_cluster"]
        for column, minimum, maximum in (
            ("age", active.min_age, active.max_age),
            ("overall", active.min_overall, active.max_overall),
        ):
            values = frame[column].to_numpy()
            if minimum is not None:
                mask &= values >= minimum
            if maximum is not None:
                mask &= values <= maximum
        if active.positions:
            positions_mask = np.zeros(len(repo), dtype=bool)
            for position in active.positions:
                if position in repo._position_masks:
                    positions_mask |= repo._position_masks[position]
            mask &= positions_mask
        for column, selected in (
            ("gender", active.genders),
            ("team", active.teams),
            ("league", active.leagues),
            ("nationality", active.nationalities),
        ):
            if selected:
                lookup = repo._category_lookup[column]
                codes = [lookup[value] for value in selected if value in lookup]
                mask &= np.isin(repo._category_codes[column], codes)
        rows = np.flatnonzero(mask)
        total_matched = len(rows)
        if not total_matched:
            return {"target_player": target.to_dict(), "total_matched": 0, "results": []}
        # Cast before subtraction: int32 overall values and float32 style values
        # remain numerically stable. No global state or data frame is modified.
        delta = repo._matrix[rows].astype(np.float64) - repo._matrix[target_row]
        style_distance = np.linalg.norm(delta, axis=1)
        overall_diff = frame["overall"].to_numpy()[rows].astype(np.int64) - int(target["overall"])
        overall_distance = np.abs(overall_diff) / 20.0
        total_distance = (1 - overall_weight) * style_distance + overall_weight * overall_distance
        scores = 1 / (1 + total_distance)
        # A deterministic secondary ordering makes repeated filtering reproducible.
        ids = frame["player_id"].to_numpy()[rows]
        order = np.lexsort((ids, np.abs(overall_diff), -scores))[:top_n]
        result = frame.iloc[rows[order]].copy()
        for column, values in (
            ("similarity_score", scores),
            ("overall_diff", overall_diff),
            ("style_distance", style_distance),
            ("overall_distance", overall_distance),
            ("total_distance", total_distance),
        ):
            result[column] = values[order]
        return {
            "target_player": target.to_dict(),
            "total_matched": total_matched,
            "results": result.to_dict(orient="records"),
        }
