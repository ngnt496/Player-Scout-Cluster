"""Cấu hình đường dẫn, danh sách cột và tham số cho Model."""

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
ARTIFACTS_DIR = ROOT_DIR / "artifacts"

CLEAN_DATA_PATH = DATA_DIR / "players_29_attributes.csv"
STYLE_MATRIX_PATH = DATA_DIR / "style_matrix.npy"
CLUSTERED_DATA_PATH = DATA_DIR / "players_clustered.parquet"

STYLE_CONFIG_PATH = ARTIFACTS_DIR / "style_config.json"
KMEANS_MODEL_PATH = ARTIFACTS_DIR / "kmeans_model.joblib"
CLUSTER_PROFILES_PATH = ARTIFACTS_DIR / "cluster_profiles.json"

K1_EVAL_CHART_PATH = ARTIFACTS_DIR / "k1_evaluation.png"

ATTRS = [
    "crossing",
    "finishing",
    "heading_accuracy",
    "short_passing",
    "volleys",
    "dribbling",
    "curve",
    "fk_accuracy",
    "long_passing",
    "ball_control",
    "acceleration",
    "sprint_speed",
    "agility",
    "reactions",
    "balance",
    "shot_power",
    "jumping",
    "stamina",
    "strength",
    "long_shots",
    "aggression",
    "interceptions",
    "positioning",
    "vision",
    "penalties",
    "composure",
    "defensive_awareness",
    "standing_tackle",
    "sliding_tackle",
]

META_COLS = [
    "player_id",
    "name",
    "positions",
    "primary_position",
    "age",
    "overall",
    "gender",
    "nationality",
    "league",
    "team",
    "photo_url",
]

K_RANGE = range(2, 13)      # Tầng 1: quét đầy đủ K1 trong [2, 12] để đánh giá toàn diện
K1_MIN_DOMAIN = 6           # Ngưỡng tối thiểu về nghiệp vụ để tách đủ 6 đại nhóm vai trò
SUB_K_RANGE = range(2, 5)   # Tầng 2: thử nghiệm k2 trong [2, 4] cho mỗi cụm tầng 1
MIN_SUBCLUSTER_SIZE = 150   # Ngưỡng tối thiểu số cầu thủ mỗi cụm con để tránh cụm nhiễu
RANDOM_STATE = 42
STABILITY_SEEDS = [0, 17, 99, 123]
EPS = 1e-8
