from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import system_app.app as app_module

APP = str(Path(__file__).resolve().parents[1] / "streamlit_app.py")


@pytest.fixture
def app(tmp_path, monkeypatch):
    monkeypatch.setattr(app_module, "ROOT", tmp_path)
    monkeypatch.setenv("SCOUT_ARTIFACT_ROOT", str(tmp_path))
    app_module.load_matcher.clear()
    at = AppTest.from_file(APP).run(timeout=20)
    assert not at.exception
    return at


def metric(app, label):
    return next(element.value for element in app.metric if element.label == label)


def test_offline_demo_starts_and_discloses_synthetic_data(app):
    assert app.radio(key="data_source").value == "Demo"
    assert "giả lập" in app.warning[0].value
    assert len(app.dataframe) == 2
    assert len(app.dataframe[1].value) == 29
    assert metric(app, "Đang hiển thị") == "10"


def test_repeated_filter_changes_keep_target_and_reset_restores_defaults(app):
    target = app.selectbox(key="target_player_id").value
    app.slider(key="filter_top_n").set_value(3).run()
    assert not app.exception
    assert metric(app, "Đang hiển thị") == "3"
    app.toggle(key="filter_same_cluster").set_value(False).run()
    app.slider(key="filter_weight").set_value(1.0).run()
    app.multiselect(key="filter_positions").set_value(["CM"]).run()
    assert not app.exception
    assert app.selectbox(key="target_player_id").value == target
    assert app.dataframe[0].value["positions"].map(lambda v: "CM" in v.split()).all()
    app.button[0].click().run()
    assert not app.exception
    assert app.selectbox(key="target_player_id").value == target
    assert app.slider(key="filter_top_n").value == 10
    assert app.slider(key="filter_weight").value == 0.2
    assert app.toggle(key="filter_same_cluster").value is True
    assert app.multiselect(key="filter_positions").value == []


def test_unsuccessful_search_keeps_target_and_successful_search_selects_match(app):
    target = app.selectbox(key="target_player_id").value
    app.text_input(key="player_search").set_value("zzzz-no-player").run()
    assert not app.exception
    assert app.selectbox(key="target_player_id").value == target
    assert app.info
    app.text_input(key="player_search").set_value("demo-0001").run()
    assert not app.exception
    assert app.selectbox(key="target_player_id").value == "demo-0001"


def test_submitted_search_updates_target_and_filters_keep_that_target(app):
    current = app.selectbox(key="target_player_id").value
    new_target = "demo-0000" if current != "demo-0000" else "demo-0001"
    app.text_input(key="player_search").set_value(new_target).run()
    assert not app.exception
    assert app.selectbox(key="target_player_id").value == new_target
    app.slider(key="filter_top_n").set_value(3).run()
    assert not app.exception
    assert app.selectbox(key="target_player_id").value == new_target


def test_manual_choice_among_search_matches_survives_reruns_and_search_clear(app):
    repo = app_module.synthetic_matcher().repository
    matches = repo.search("demo", limit=2)
    app.text_input(key="player_search").set_value("demo").run()
    assert app.selectbox(key="target_player_id").value == matches[0]["player_id"]
    chosen = matches[1]["player_id"]
    app.selectbox(key="target_player_id").select(chosen).run()
    app.slider(key="filter_top_n").set_value(4).run()
    assert not app.exception
    assert app.selectbox(key="target_player_id").value == chosen
    app.text_input(key="player_search").set_value("").run()
    assert not app.exception
    assert app.selectbox(key="target_player_id").value == chosen


def test_empty_results_are_recoverable(app):
    app.multiselect(key="filter_teams").set_value(["Demo FC 1"]).run()
    app.multiselect(key="filter_leagues").set_value(["Demo League 2"]).run()
    assert not app.exception
    assert metric(app, "Ứng viên phù hợp") == "0"
    assert not app.dataframe
    app.button[0].click().run()
    assert metric(app, "Đang hiển thị") == "10"


def test_model_mode_missing_artifacts_shows_actionable_error(app):
    app.radio(key="data_source").set_value("Dữ liệu mô hình").run()
    assert not app.exception
    assert "players_clustered.parquet" in app.error[0].value
    app.radio(key="data_source").set_value("Demo").run()
    assert not app.exception and not app.error


def test_model_bundle_from_external_root_and_no_reloads_on_filters(bundle, monkeypatch):
    monkeypatch.setenv("SCOUT_ARTIFACT_ROOT", str(bundle))
    app_module.load_matcher.clear()
    loads = []
    original_load = app_module.PlayerRepository.load

    def tracked_load(root):
        loads.append(root)
        return original_load(root)

    monkeypatch.setattr(app_module.PlayerRepository, "load", tracked_load)
    at = AppTest.from_file(APP).run(timeout=20)
    assert not at.exception
    assert at.radio(key="data_source").value == "Dữ liệu mô hình"
    assert at.warning  # A demo bundle cannot lose its warning through the model-mode toggle.
    target = at.selectbox(key="target_player_id").value
    at.slider(key="filter_top_n").set_value(4).run()
    at.toggle(key="filter_same_cluster").set_value(False).run()
    assert not at.exception
    assert len(loads) == 1
    assert at.selectbox(key="target_player_id").value == target
