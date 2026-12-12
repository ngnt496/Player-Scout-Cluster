import json

import numpy as np
import pytest

from system_app.repository import (
    DataContractError,
    PlayerRepository,
    artifact_signature,
)
from system_app.schema import FEATURE_COLUMNS


def rebuild(repository, *, frame=None, matrix=None, profiles=None, config=None):
    return PlayerRepository(
        repository.players if frame is None else frame,
        repository._matrix if matrix is None else matrix,
        repository._profiles if profiles is None else profiles,
        config,
    )


def test_bundle_roundtrip_and_shuffled_storage(bundle, repository):
    frame = repository.players.sample(frac=1, random_state=20)
    frame.to_parquet(bundle / "data/players_clustered.parquet", index=False)
    loaded = PlayerRepository.load(bundle)
    assert loaded.is_demo
    assert loaded.players.equals(repository.players)
    np.testing.assert_array_equal(loaded._matrix, repository._matrix)


def test_missing_artifact_actionable(tmp_path):
    with pytest.raises(DataContractError, match="players_clustered.parquet"):
        PlayerRepository.load(tmp_path)


@pytest.mark.parametrize(
    "case",
    [
        "missing_column",
        "duplicate_id",
        "duplicate_row",
        "gk",
        "primary_mismatch",
        "age_float",
        "null_age",
        "skill_range",
        "negative_cluster",
        "cluster_distance",
        "null_team",
        "invalid_gender",
        "blank_name",
        "bad_position",
    ],
)
def test_invalid_player_contract_rejected(repository, case):
    frame = repository.players
    if case == "missing_column":
        frame = frame.drop(columns="crossing")
    elif case == "duplicate_id":
        frame.loc[1, "player_id"] = frame.loc[0, "player_id"]
    elif case == "duplicate_row":
        frame.loc[1, "row_idx"] = 0
    elif case == "gk":
        frame.loc[0, "positions"] = "ST GK"
    elif case == "primary_mismatch":
        frame.loc[0, "primary_position"] = "CB"
    elif case == "age_float":
        frame["age"] = frame["age"].astype(float)
    elif case == "null_age":
        frame["age"] = frame["age"].astype("Int32")
        frame.loc[0, "age"] = None
    elif case == "skill_range":
        frame.loc[0, "finishing"] = 101
    elif case == "negative_cluster":
        frame.loc[0, "style_cluster"] = -1
    elif case == "cluster_distance":
        frame.loc[0, "cluster_distance"] = float("inf")
    elif case == "null_team":
        frame.loc[0, "team"] = None
    elif case == "invalid_gender":
        frame.loc[0, "gender"] = "unknown"
    elif case == "blank_name":
        frame.loc[0, "name"] = " "
    elif case == "bad_position":
        frame.loc[0, "positions"] = "ST unknown"
    with pytest.raises(DataContractError):
        rebuild(repository, frame=frame)


@pytest.mark.parametrize(
    "case", ["float64", "shape", "nan", "reordered_rows", "reordered_features"]
)
def test_matrix_errors_caught(repository, case):
    matrix = repository._matrix.copy()
    if case == "float64":
        matrix = matrix.astype(np.float64)
    elif case == "shape":
        matrix = matrix[:-1]
    elif case == "nan":
        matrix[0, 0] = np.nan
    elif case == "reordered_rows":
        matrix = matrix[::-1]
    elif case == "reordered_features":
        matrix = matrix[:, ::-1]
    with pytest.raises(DataContractError):
        rebuild(repository, matrix=matrix)


@pytest.mark.parametrize("case", ["missing_profile", "count", "label", "attributes", "description"])
def test_profiles_cannot_silently_disagree(repository, case):
    profiles = json.loads(json.dumps(repository._profiles))
    if case == "missing_profile":
        profiles.pop("0")
    elif case == "count":
        profiles["0"]["player_count"] += 1
    elif case == "label":
        profiles["0"]["name"] = "wrong label"
    elif case == "attributes":
        profiles["0"]["top_attributes"] = ["overall"]
    elif case == "description":
        profiles["0"]["description"] = ""
    with pytest.raises(DataContractError):
        rebuild(repository, profiles=profiles)


def test_feature_order_config_is_verified(repository):
    config = {
        "feature_columns": list(reversed(FEATURE_COLUMNS)),
        "normalization": {"method": "row_zscore", "epsilon": 1e-8, "ddof": 0},
    }
    with pytest.raises(DataContractError, match="thứ tự"):
        rebuild(repository, config=config)


def test_config_optional_and_joblib_never_needed(bundle):
    (bundle / "artifacts/style_config.json").unlink()
    (bundle / "artifacts/kmeans_model.joblib").write_bytes(b"not a real model")
    assert len(PlayerRepository.load(bundle)) == 60


def test_search_literal_accent_insensitive_and_duplicate_names(repository):
    frame = repository.players
    frame.loc[0, "name"] = "Đặng Văn Lâm [x]"
    frame.loc[1, "name"] = frame.loc[0, "name"]
    repo = rebuild(repository, frame=frame)
    found = repo.search("dang van")
    assert {player["player_id"] for player in found} == {"demo-0000", "demo-0001"}
    assert len(repo.search("[x]")) == 2
    assert repo.search(".*") == []
    assert repo.search("zzzzzzzzzzzzzzzz") == []
    assert len(repo.search(limit=3)) == 3


def test_repository_returns_copies_and_readonly_vectors(repository):
    frame = repository.players
    frame.loc[0, "name"] = "mutated"
    assert repository.get_player("demo-0000")["name"] != "mutated"
    profile = repository.cluster_profile(0)
    profile["name"] = "mutated"
    assert repository.cluster_profile(0)["name"] != "mutated"
    with pytest.raises(ValueError):
        repository._matrix[0, 0] = 0


def test_cache_signature_changes_on_new_config(bundle):
    before = artifact_signature(bundle)
    config_file = bundle / "artifacts/style_config.json"
    config_file.write_text(config_file.read_text() + "\n", encoding="utf-8")
    assert artifact_signature(bundle) != before


def test_corrupt_json_and_npy_fail_cleanly(bundle):
    profiles = bundle / "artifacts/cluster_profiles.json"
    profiles.write_text("bad json", encoding="utf-8")
    with pytest.raises(DataContractError, match="JSON"):
        PlayerRepository.load(bundle)
    (bundle / "data/style_matrix.npy").write_bytes(b"broken")
    with pytest.raises(DataContractError, match="artifact"):
        PlayerRepository.load(bundle)


def test_incomplete_matrix_copy_has_actionable_error(bundle):
    (bundle / "data/style_matrix.npy").write_bytes(b"")
    with pytest.raises(DataContractError, match="artifact"):
        PlayerRepository.load(bundle)


def test_demo_labels_remain_identifiable_when_manifest_not_copied(bundle):
    (bundle / "bundle_info.json").unlink()
    assert PlayerRepository.load(bundle).is_demo


def test_constant_attribute_row_has_valid_zero_style_vector(repository):
    frame = repository.players
    frame.loc[0, list(FEATURE_COLUMNS)] = 50
    matrix = repository._matrix.copy()
    matrix[0] = 0
    repo = rebuild(repository, frame=frame, matrix=matrix)
    assert np.isfinite(repo._matrix).all()
    assert not repo._matrix[0].any()
