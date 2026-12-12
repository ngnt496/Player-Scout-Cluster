import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from system_app.matcher import PlayerFilters, PlayerMatcher
from system_app.schema import FEATURE_COLUMNS


def test_default_excludes_target_and_limits_same_cluster(repository):
    result = PlayerMatcher(repository).match("demo-0000", top_n=3)
    assert result["target_player"]["player_id"] == "demo-0000"
    assert result["total_matched"] == 9
    assert len(result["results"]) == 3
    assert all(p["player_id"] != "demo-0000" and p["style_cluster"] == 0 for p in result["results"])
    assert set(FEATURE_COLUMNS) <= set(result["results"][0])
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize("weight", [0, 0.2, 1])
def test_scores_match_independent_formula(repository, weight):
    payload = PlayerMatcher(repository).match(
        "demo-0000", top_n=100, filters={"same_cluster_only": False}, overall_weight=weight
    )
    target = payload["target_player"]
    z_target = repository._matrix[target["row_idx"]].astype(float)
    scores = []
    for candidate in payload["results"]:
        z_candidate = repository._matrix[candidate["row_idx"]].astype(float)
        style_distance = np.sqrt(sum((z_candidate - z_target) ** 2))
        ovr_distance = abs(candidate["overall"] - target["overall"]) / 20
        expected = 1 / (1 + (1 - weight) * style_distance + weight * ovr_distance)
        assert candidate["similarity_score"] == pytest.approx(expected)
        assert candidate["overall_diff"] == candidate["overall"] - target["overall"]
        scores.append(expected)
    assert scores == sorted(scores, reverse=True)
    assert payload["total_matched"] == 59


def test_all_filter_types_use_and_across_dimensions_or_within(repository):
    # Exact singleton ranges and all metadata select only the chosen candidate
    # (except an identical metadata twin, which would also be valid).
    candidate = repository.get_player("demo-0015")
    filters = {
        "same_cluster_only": False,
        "min_age": candidate["age"],
        "max_age": candidate["age"],
        "min_overall": candidate["overall"],
        "max_overall": candidate["overall"],
        "positions": ["not-a-position", candidate["primary_position"]],
        "genders": [candidate["gender"]],
        "teams": [candidate["team"]],
        "leagues": [candidate["league"]],
        "nationalities": [candidate["nationality"]],
    }
    result = PlayerMatcher(repository).match("demo-0000", top_n=100, filters=filters)
    assert candidate["player_id"] in {p["player_id"] for p in result["results"]}
    for player in result["results"]:
        assert player["age"] == candidate["age"] and player["overall"] == candidate["overall"]
        assert candidate["primary_position"] in player["positions"].split()
        assert all(
            player[key] == candidate[key] for key in ("gender", "team", "league", "nationality")
        )


def test_secondary_position_token_matching_not_substring(repository):
    matcher = PlayerMatcher(repository)
    payload = matcher.match(
        "demo-0000", top_n=100, filters={"positions": ["CM"], "same_cluster_only": False}
    )
    expected = repository.players
    expected = expected[expected["positions"].str.split().map(lambda p: "CM" in p)]
    assert {p["player_id"] for p in payload["results"]} == set(expected["player_id"])
    # In this fixture some candidates play CAM primarily and CM secondarily.
    assert any(p["primary_position"] == "CAM" for p in payload["results"])


def test_empty_selection_means_no_constraint_and_unknown_value_means_no_matches(repository):
    matcher = PlayerMatcher(repository)
    original = matcher.match("demo-0000")
    assert matcher.match("demo-0000", filters={"teams": [], "positions": []}) == original
    for filters in ({"teams": ["does not exist"]}, {"positions": ["GK"]}):
        result = matcher.match("demo-0000", filters=filters)
        assert result["total_matched"] == 0 and result["results"] == []
        assert result["target_player"] == original["target_player"]


def test_filters_do_not_change_target_or_mutate_shared_data(repository):
    matcher = PlayerMatcher(repository)
    original = matcher.match("demo-0000")
    for _ in range(3):
        matcher.match("demo-0000", filters={"min_age": 99})
        assert matcher.match("demo-0000") == original
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda _: matcher.match("demo-0000"), range(8)))
    assert all(result == original for result in results)


def test_deterministic_ties(repository):
    payload = PlayerMatcher(repository).match(
        "demo-0000", top_n=100, filters={"same_cluster_only": False}, overall_weight=1
    )
    keys = [
        (-p["similarity_score"], abs(p["overall_diff"]), p["player_id"]) for p in payload["results"]
    ]
    assert keys == sorted(keys)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"top_n": 0},
        {"top_n": True},
        {"top_n": 1.5},
        {"overall_weight": float("nan")},
        {"overall_weight": float("inf")},
        {"overall_weight": -0.1},
        {"overall_weight": 1.1},
        {"overall_weight": True},
        {"filters": {"min_age": 30, "max_age": 20}},
        {"filters": {"min_overall": 101}},
        {"filters": {"min_age": 20.5}},
        {"filters": {"positions": "CM"}},
        {"filters": {"genders": [None]}},
        {"filters": {"same_cluster_only": "false"}},
        {"filters": {"min_ovr": 50}},
    ],
)
def test_bad_inputs_rejected(repository, kwargs):
    with pytest.raises(ValueError):
        PlayerMatcher(repository).match("demo-0000", **kwargs)


def test_unknown_player_id_and_dataclass_filters(repository):
    matcher = PlayerMatcher(repository)
    with pytest.raises(ValueError, match="player_id"):
        matcher.match("missing")
    with pytest.raises(ValueError):
        matcher.match(123)
    assert matcher.match("demo-0000", filters=PlayerFilters()) == matcher.match("demo-0000")
