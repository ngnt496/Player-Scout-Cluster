"""Vietnamese scouting interface with a persistent target and live re-filtering."""

from __future__ import annotations

import hashlib
import html
import math
import os
from pathlib import Path
from time import perf_counter
from urllib.parse import urlparse

import pandas as pd
import streamlit as st

from system_app.charts import attribute_bar_chart, comparison_table, radar_chart
from system_app.demo import build_demo_repository
from system_app.matcher import PlayerMatcher
from system_app.repository import DataContractError, PlayerRepository, artifact_signature
from system_app.schema import ATTRIBUTE_LABELS

ROOT = Path(__file__).resolve().parents[1]
FILTER_KEYS = (
    "filter_age",
    "filter_overall",
    "filter_positions",
    "filter_genders",
    "filter_leagues",
    "filter_teams",
    "filter_nationalities",
    "filter_same_cluster",
    "filter_top_n",
    "filter_weight",
)


@st.cache_resource(show_spinner="Đang nạp và kiểm tra dữ liệu…", max_entries=4)
def load_matcher(root: str, signature: tuple) -> PlayerMatcher:
    return PlayerMatcher(PlayerRepository.load(root))


@st.cache_resource(show_spinner=False)
def synthetic_matcher() -> PlayerMatcher:
    return PlayerMatcher(build_demo_repository())


def reset_filters() -> None:
    for key in FILTER_KEYS:
        st.session_state.pop(key, None)


def reset_source() -> None:
    reset_filters()
    for key in ("target_player_id", "player_search", "dataset_signature"):
        st.session_state.pop(key, None)


def profile_card(player: dict, repo: PlayerRepository, *, heading: str) -> None:
    profile = repo.cluster_profile(player["style_cluster"])
    with st.container(border=True):
        st.caption(heading)
        photo, details, rating = st.columns([1, 4, 1])
        with photo:
            parsed = urlparse(player["photo_url"])
            if parsed.scheme == "https" and parsed.hostname:
                st.image(player["photo_url"], width=100)
            else:
                initials = "".join(part[0] for part in player["name"].split()[:2])
                st.markdown(
                    f'<div class="portrait">{html.escape(initials)}</div>',
                    unsafe_allow_html=True,
                )
        with details:
            st.subheader(player["name"])
            st.write(f"{player['positions']} · {player['age']} tuổi · {player['nationality']}")
            st.caption(f"{player['team']} · {player['league']} · {player['gender']}")
        with rating:
            st.metric("OVR", player["overall"])
        st.write(f"**{profile['name']}**")
        st.caption(profile["description"])
        st.caption(
            "Đặc trưng cụm: "
            + " · ".join(ATTRIBUTE_LABELS[feature] for feature in profile["top_attributes"])
        )


def range_widget(label: str, bounds: tuple[int, int], key: str) -> tuple[int, int]:
    low, high = bounds
    if low == high:
        st.caption(f"{label}: {low}")
        return bounds
    return st.slider(label, low, high, (low, high), key=key)


def filter_panel(repo: PlayerRepository) -> tuple[dict, int, float]:
    options = repo.filter_options()
    with st.expander("Bộ lọc ứng viên", expanded=True):
        c1, c2, c3 = st.columns([2, 2, 1])
        with c1:
            age = range_widget("Khoảng tuổi", repo.bounds("age"), "filter_age")
            positions = st.multiselect("Vị trí có thể chơi", options["positions"], key="filter_positions")
            leagues = st.multiselect("Giải đấu", options["league"], key="filter_leagues")
        with c2:
            overall = range_widget("Khoảng OVR", repo.bounds("overall"), "filter_overall")
            genders = st.multiselect("Giới tính", options["gender"], key="filter_genders")
            teams = st.multiselect("Câu lạc bộ", options["team"], key="filter_teams")
        with c3:
            same_cluster = st.toggle("Chỉ trong cùng cụm lối chơi", value=True, key="filter_same_cluster")
            top_n = st.slider("Số ứng viên Top N", 1, 100, 10, key="filter_top_n")
            weight = st.slider(
                "Trọng số OVR",
                0.0,
                1.0,
                0.2,
                step=0.05,
                key="filter_weight",
                help="0: chỉ so lối chơi. 1: chỉ so độ gần OVR. Mặc định 0,2.",
            )
        c_nat, c_reset = st.columns([4, 1])
        with c_nat:
            nationalities = st.multiselect(
                "Quốc tịch", options["nationality"], key="filter_nationalities"
            )
        with c_reset:
            st.write("")
            st.button("Đặt lại bộ lọc", on_click=reset_filters, width="stretch")
    return (
        {
            "positions": positions,
            "min_age": age[0],
            "max_age": age[1],
            "min_overall": overall[0],
            "max_overall": overall[1],
            "genders": genders,
            "teams": teams,
            "leagues": leagues,
            "nationalities": nationalities,
            "same_cluster_only": same_cluster,
        },
        top_n,
        weight,
    )


def choose_target(repo: PlayerRepository) -> str | None:
    st.subheader("Chọn cầu thủ mục tiêu")
    frame = repo._players
    ordered_rows = repo._search_order
    ids = frame.iloc[ordered_rows]["player_id"].tolist()
    names = frame.iloc[ordered_rows]["name"].tolist()
    teams = frame.iloc[ordered_rows]["team"].tolist()
    overalls = frame.iloc[ordered_rows]["overall"].tolist()
    positions = frame.iloc[ordered_rows]["primary_position"].tolist()
    display_map = {
        pid: f"{name} · {pos} · OVR {ovr} · {team} (#{pid})"
        for pid, name, pos, ovr, team in zip(ids, names, positions, overalls, teams)
    }
    return st.selectbox(
        "Nhập tên, CLB hoặc mã cầu thủ",
        ids,
        index=None,
        key="target_player_id",
        placeholder="⚽ Gõ tên cầu thủ để tìm & chọn (VD: Salah, Mbappé, Haaland)...",
        format_func=lambda player_id: display_map[player_id],
    )


def render_results(payload: dict, elapsed_ms: float, repo: PlayerRepository) -> None:
    st.subheader("Cầu thủ có lối chơi tương đồng")
    matched, latency, count = st.columns(3)
    matched.metric("Ứng viên phù hợp", f"{payload['total_matched']:,}")
    count.metric("Đang hiển thị", len(payload["results"]))
    latency.metric("Thời gian truy vấn", f"{elapsed_ms:.1f} ms")
    if not payload["results"]:
        st.info("Không có ứng viên phù hợp. Hãy mở rộng khoảng tuổi, OVR hoặc phạm vi cụm.")
        return
    results = pd.DataFrame(payload["results"])
    summary = results[
        [
            "name",
            "similarity_score",
            "overall",
            "overall_diff",
            "age",
            "positions",
            "team",
            "league",
            "nationality",
            "gender",
            "style_label",
        ]
    ].copy()
    summary.insert(0, "rank", range(1, len(summary) + 1))
    summary["similarity_score"] *= 100

    page_size = 10
    total_pages = max(1, math.ceil(len(summary) / page_size))
    if total_pages > 1:
        p_col, info_col = st.columns([1, 3])
        with p_col:
            page = st.selectbox(
                "Trang",
                range(1, total_pages + 1),
                key=f"results_page_{len(summary)}",
                format_func=lambda p: f"Trang {p}/{total_pages}",
            )
        start = (page - 1) * page_size
        end = min(start + page_size, len(summary))
        with info_col:
            st.caption(f"Đang hiển thị hạng {start + 1}–{end} trong tổng số {len(summary)} ứng viên")
    else:
        page, start, end = 1, 0, len(summary)

    page_summary = summary.iloc[start:end]
    fingerprint = hashlib.sha256(
        (
            payload["target_player"]["player_id"]
            + "|"
            + "|".join(results["player_id"])
            + "|"
            + str(results["similarity_score"].tolist())
        ).encode()
    ).hexdigest()[:16]
    event = st.dataframe(
        page_summary,
        hide_index=True,
        width="stretch",
        on_select="rerun",
        selection_mode="single-row",
        key=f"ranking_{fingerprint}_p{page}",
        column_config={
            "rank": st.column_config.NumberColumn("#", format="%d"),
            "name": "Cầu thủ",
            "overall": "OVR",
            "age": "Tuổi",
            "positions": "Vị trí",
            "team": "CLB",
            "league": "Giải đấu",
            "nationality": "Quốc tịch",
            "gender": "Giới tính",
            "style_label": "Lối chơi",
            "overall_diff": st.column_config.NumberColumn("Δ OVR", format="%+d"),
            "similarity_score": st.column_config.ProgressColumn(
                "Tương đồng", min_value=0, max_value=100, format="%.1f%%"
            ),
        },
    )
    st.caption("Điểm tương đồng là điểm xếp hạng theo khoảng cách, không phải xác suất.")
    st.download_button(
        "Tải danh sách CSV",
        results.to_csv(index=False).encode("utf-8-sig"),
        file_name="similar_players.csv",
        mime="text/csv",
    )
    selected_rows = event.selection.rows
    selected_index = (
        start + selected_rows[0]
        if selected_rows and (start + selected_rows[0]) < len(results)
        else start
    )
    selected_id = st.selectbox(
        "Chọn ứng viên để so sánh (hoặc bấm một hàng trong bảng)",
        results["player_id"].tolist(),
        index=selected_index,
        key=f"comparison_{fingerprint}_{selected_index}",
        format_func=lambda player_id: f"{repo.get_player(player_id)['name']} · #{player_id}",
    )
    candidate = next(player for player in payload["results"] if player["player_id"] == selected_id)
    target = payload["target_player"]
    st.subheader("Đối chiếu cầu thủ")
    profile_card(candidate, repo, heading="ỨNG VIÊN ĐƯỢC CHỌN")
    overview, bars, values = st.tabs(["Tổng quan", "29 chỉ số", "Bảng chi tiết"])
    with overview:
        st.plotly_chart(radar_chart(target, candidate), width="stretch")
        st.caption("Radar hiển thị trung bình 7 nhóm chỉ số gốc; xếp hạng dùng đủ 29 feature.")
        st.write(
            f"Khoảng cách lối chơi: **{candidate['style_distance']:.4f}** · "
            f"Chênh lệch OVR: **{candidate['overall_diff']:+d}** · "
            f"Điểm tương đồng: **{candidate['similarity_score']:.2%}**"
        )
    with bars:
        st.plotly_chart(attribute_bar_chart(target, candidate), width="stretch")
    with values:
        st.dataframe(comparison_table(target, candidate), hide_index=True, width="stretch")


def main() -> None:
    st.set_page_config(
        page_title="Player Scout Style Lab",
        page_icon="⚽",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    st.markdown(
        """
    <style>
      .block-container { max-width: 1400px; padding-top: 2rem; }
      h1 { letter-spacing: -0.03em; }
      .portrait { background: #203a42; color: #53e3ae; border-radius: 18px;
        height: 90px; width: 90px; display: grid; place-items: center; font-size: 1.8rem; }
      [data-testid="stMetricValue"] { color: #53e3ae; }
    </style>
    """,
        unsafe_allow_html=True,
    )
    st.title("⚽ Player Scout Style Lab")
    st.caption("Tìm cầu thủ tương đồng từ hồ sơ 29 kỹ năng và khám phá phương án phù hợp với bạn.")
    model_root = Path(os.environ.get("SCOUT_ARTIFACT_ROOT", str(ROOT))).resolve()
    with st.sidebar:
        st.caption("PLAYER SCOUT STYLE LAB")
        default_mode = 0 if (model_root / "data/players_clustered.parquet").is_file() else 1
        mode = st.radio(
            "Nguồn dữ liệu",
            ["Dữ liệu mô hình", "Demo"],
            index=default_mode,
            key="data_source",
            on_change=reset_source,
        )
    try:
        if mode == "Demo":
            demo_root = ROOT / ".demo"
            if (demo_root / "data/players_clustered.parquet").is_file():
                signature = artifact_signature(demo_root)
                matcher = load_matcher(str(demo_root), signature)
            else:
                signature = ("synthetic-v1",)
                matcher = synthetic_matcher()
        else:
            signature = artifact_signature(model_root)
            matcher = load_matcher(str(model_root), signature)
    except (DataContractError, OSError) as exc:
        st.error(str(exc))
        st.info("Đặt artifact đúng thư mục theo README, hoặc chọn Demo ở thanh bên.")
        st.stop()
    repo = matcher.repository
    dataset_identity = (mode, signature)
    if st.session_state.get("dataset_signature") != dataset_identity:
        reset_filters()
        st.session_state.pop("target_player_id", None)
        st.session_state["dataset_signature"] = dataset_identity
    if mode == "Demo" or repo.is_demo:
        st.warning(
            "DEMO — Cụm được gán tạm theo vị trí chính, chưa phải kết quả K-Means. "
            + (
                "Đang dùng 180 hồ sơ giả lập."
                if signature == ("synthetic-v1",)
                else "Hồ sơ và chỉ số lấy từ CSV demo đã chuẩn bị."
            )
        )
    target_id = choose_target(repo)
    if not target_id:
        st.info(f"Đã nạp {len(repo):,} cầu thủ ngoài sân · {repo.cluster_count} cụm lối chơi. Hãy nhập và chọn một cầu thủ để bắt đầu.")
        return
    profile_card(repo.get_player(target_id), repo, heading="CẦU THỦ MỤC TIÊU")
    filters, top_n, weight = filter_panel(repo)
    started = perf_counter()
    payload = matcher.match(target_id, top_n=top_n, filters=filters, overall_weight=weight)
    elapsed = (perf_counter() - started) * 1000
    render_results(payload, elapsed, repo)
    with st.expander("Cách tính độ tương đồng"):
        st.latex(r"D=(1-w)\,\|z_c-z_t\|_2+w\,\frac{|OVR_c-OVR_t|}{20}")
        st.latex(r"similarity=\frac{1}{1+D}")
        st.write(
            "Mỗi hồ sơ được chuẩn hóa Z-score theo hàng để so cấu trúc điểm mạnh và điểm yếu. "
            "Bộ lọc áp dụng cho ứng viên trước khi xếp hạng; cầu thủ mục tiêu luôn bị loại."
        )
