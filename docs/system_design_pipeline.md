# System Design & Pipeline: Hệ thống Phân cụm Lối chơi & Gợi ý Cầu thủ Tương đồng (EA Sports FC)

## 1. Tổng quan & Mục tiêu Kiến trúc

Hệ thống phân cụm cầu thủ đá sân (**loại trừ Thủ môn - `GK`**) dựa trên **lối chơi thực tế (Playing Style / Archetype)** thông qua **29 chỉ số kỹ năng chi tiết** thay vì chỉ phân loại theo điểm đánh giá tổng quát (`overall`), đồng thời cung cấp ứng dụng cho phép người dùng:
1. Tìm kiếm và chọn một cầu thủ mục tiêu (`target_player`).
2. Truy xuất danh sách **Top $N$ cầu thủ tương đồng** về lối chơi.
3. Xem hồ sơ (ảnh `photo_url`, CLB, giải đấu, quốc tịch, tuổi, vị trí, `overall`) và chi tiết **29 chỉ số kỹ năng** của từng cầu thủ.
4. **Thay đổi bộ lọc nhiều lần tùy ý** (tuổi, `overall`, vị trí, giới tính, giải đấu, CLB, quốc tịch, phạm vi cụm, số lượng $N$...) ngay trên phiên làm việc hiện tại với tốc độ phản hồi tức thì.

### Luồng Pipeline & Mô hình phối hợp 2 Team

```text
           [ EA Sports FC Ratings API (drop-api.ea.com) ]
                                  │
                                  ▼
     ┌────────────────────────────────────────────────────────┐
     │      GIAI ĐOẠN 0: THU THẬP & TIỀN XỬ LÝ CƠ BẢN         │
     │               (data_crawl_preprocess/)                 │
     │                                                        │
     │  1. ea_ratings_scraper.py -> data/players_raw.csv      │
     │  2. preprocess.ipynb (loại GK, tính age, chuẩn hóa 29  │
     │     chỉ số) -> data/players_29_attributes.csv          │
     └────────────────────────────┬───────────────────────────┘
                                  │
                                  ▼
     ┌────────────────────────────────────────────────────────┐
     │         TEAM MODEL (Feature Eng + 2-Tier K-Means)      │
     │                                                        │
     │  1. Row-wise Z-score trên 29 chỉ số -> style_matrix.npy│
     │  2. Tầng 1: K-Means toàn cục (K1=6 đại nhóm lối chơi)  │
     │  3. Tầng 2: Chuẩn hóa nội cụm + K-Means con -> 12 cụm  │
     │     playstyle chi tiết                                 │
     │  4. Export Data Contract Artifacts                     │
     └────────────────────────────┬───────────────────────────┘
                                  │
          ┌───────────────────────┴───────────────────────┐
          ▼                                               ▼
[ data/players_clustered.parquet ]             [ data/style_matrix.npy ]
[ artifacts/cluster_profiles.json ]            [ artifacts/kmeans_model.joblib ]
          │                                               │
          └───────────────────────┬───────────────────────┘
                                  ▼
     ┌────────────────────────────────────────────────────────┐
     │       TEAM SYSTEM (Search, Dynamic Filter & UI)        │
     │                                                        │
     │  1. Nạp Data Contract Artifacts vào bộ nhớ             │
     │  2. Chọn cầu thủ mục tiêu -> lấy cụm & vector lối chơi │
     │  3. Filter động nhiều lần (tuổi, OVR, vị trí, giải...) │
     │  4. Tính độ tương đồng -> xếp hạng Top N cầu thủ       │
     │  5. Hiển thị hồ sơ, 29 chỉ số & biểu đồ so sánh        │
     └────────────────────────────────────────────────────────┘
```

---

## 2. Cấu trúc Thư mục Dự án (Repository Structure)

```text
Project/
├── data/
│   ├── players_raw.csv                    # [Đã có] 17,873 cầu thủ thô từ EA API (bao gồm GK)
│   ├── players_29_attributes.csv          # 15,859 cầu thủ ngoài sân sạch với 29 chỉ số
│   ├── players_clustered.parquet          # Bảng cầu thủ đá sân đầy đủ thuộc tính + nhãn cụm
│   └── style_matrix.npy                   # Ma trận vector lối chơi chuẩn hóa (N x 29, float32)
├── data_crawl_preprocess/                 # [Đã có] Thu thập & tiền xử lý dữ liệu ban đầu
│   ├── ea_ratings_scraper.py              # Script cào dữ liệu thô từ EA Sports FC API
│   └── preprocess.ipynb                   # Notebook lọc GK, tính age, chuẩn hóa 29 chỉ số
├── artifacts/                             # Artifact mô hình từ TEAM MODEL
│   ├── kmeans_model.joblib                # Mô hình K-Means 2 tầng đã huấn luyện
│   ├── style_config.json                  # Danh sách 29 cột kỹ năng & tham số chuẩn hóa
│   ├── cluster_profiles.json              # Tên gọi, mô tả và thống kê đặc trưng 12 cụm
│   └── k1_evaluation.png                  # Biểu đồ Elbow, Silhouette/DB & so sánh K1=5 vs K1=6
├── model_pipeline/                        # Mã nguồn của TEAM MODEL
│   ├── __init__.py
│   ├── config.py                          # Định nghĩa tên cột, đường dẫn, dải K thử nghiệm
│   ├── features.py                        # Tạo vector lối chơi style_matrix.npy từ CSV sạch
│   └── train_kmeans.py                    # Đánh giá K (Elbow/Silhouette), train & xuất artifacts
├── system_app/                            # Mã nguồn của TEAM SYSTEM
│   ├── __init__.py
│   ├── repository.py                      # Nạp và quản lý dữ liệu từ Data Contract
│   ├── matcher.py                         # Bộ lọc đa điều kiện & tính điểm tương đồng Top N
│   └── app.py                             # Giao diện người dùng (xem chỉ số, lọc lại liên tục)
├── docs/                                  # (Ignore trên Git) Tài liệu thiết kế dự án
│   └── system_design_pipeline.md          # Tài liệu thiết kế hệ thống & pipeline (file này)
├── tests/                                 # Kiểm thử Data Contract, matcher & app
├── streamlit_app.py                       # Điểm khởi chạy giao diện Streamlit
├── .gitignore
├── README.md
└── requirements.txt
```

---

## 3. Hợp đồng Dữ liệu (Data Contract) giữa Team Model & Team System

Để hai team phát triển độc lập mà không xung đột khi ghép nối, các artifact đầu ra của **Team Model** (và cũng là đầu vào của **Team System**) phải tuân thủ quy chuẩn sau:

### 3.1. File `data/players_clustered.parquet`
* **Phạm vi:** Chỉ gồm cầu thủ đá sân (đã loại bỏ hoàn toàn `GK`), chỉ số dòng `row_idx` đánh số liên tục từ `0` đến `N - 1` (`N = 14,412` cầu thủ nam ngoài sân sau bước tiền xử lý).
* **Các cột bắt buộc:**
  * **Liên kết & Định danh:** `row_idx` (`int64`, `0..N-1`), `player_id` (`str`), `name` (`str`).
  * **Thuộc tính dùng để lọc & hiển thị:**
    * `positions` (`str` — các vị trí phân tách dấu cách, VD: `"RM RW"`) và `primary_position` (`str`, VD: `"RM"`)
    * `age` (`int32`, tính từ `birthdate`)
    * `overall` (`int32`)
    * `gender` (`str` — `"Men's Football"` hoặc `"Women's Football"`)
    * `nationality` (`str`), `league` (`str`), `team` (`str`)
    * `photo_url` (`str` — link ảnh chân dung cầu thủ từ EA CDN)
  * **29 cột chỉ số kỹ năng gốc (`int32`):**
    * `crossing`, `finishing`, `heading_accuracy`, `short_passing`, `volleys`
    * `dribbling`, `curve`, `fk_accuracy`, `long_passing`, `ball_control`
    * `acceleration`, `sprint_speed`, `agility`, `reactions`, `balance`
    * `shot_power`, `jumping`, `stamina`, `strength`, `long_shots`
    * `aggression`, `interceptions`, `positioning`, `vision`, `penalties`, `composure`
    * `defensive_awareness`, `standing_tackle`, `sliding_tackle`
  * **Kết quả phân cụm từ Model:**
    * `style_cluster` (`int32` — ID cụm từ `0` đến `K - 1`)
    * `style_label` (`str` — tên gọi lối chơi của cụm, VD: `"Direct Pace Attacker"`)
    * `cluster_distance` (`float32` — khoảng cách từ cầu thủ tới tâm cụm của chính họ)

### 3.2. File `data/style_matrix.npy`
* **Định dạng:** NumPy `ndarray`, kiểu `float32`, kích thước `(N, 29)`.
* **Ràng buộc:** Số hàng `N` phải bằng đúng số dòng của `players_clustered.parquet`. Hàng thứ `i` (`style_matrix[i]`) là vector đặc trưng lối chơi của cầu thủ có `row_idx == i`.

### 3.3. File `artifacts/cluster_profiles.json`
Cấu trúc JSON mô tả từng cụm để giao diện hiển thị giải thích cho người dùng:
```json
{
  "0": {
    "name": "Direct Pace Attacker",
    "description": "Thiên về tốc độ bứt phá, di chuyển không bóng và dứt điểm",
    "player_count": 1850,
    "top_attributes": ["sprint_speed", "acceleration", "finishing"]
  },
  "1": {
    "name": "Deep-Lying Playmaker",
    "description": "Nổi bật ở chuyền ngắn, chuyền dài, tầm nhìn và giữ nhịp trận đấu",
    "player_count": 2140,
    "top_attributes": ["short_passing", "long_passing", "vision"]
  }
}
```

---

## 4. Đặc tả Input / Output Chi tiết từng Công đoạn

### Giai đoạn 0: Thu thập & Tiền xử lý (`data_crawl_preprocess/`)

1. **`ea_ratings_scraper.py` (Thu thập dữ liệu thô):**
   * **Input:** EA Sports FC Ratings API (`https://drop-api.ea.com/rating/ea-sports-fc`, phân trang `limit=100`).
   * **Output:** `data/players_raw.csv` (`17,873` bản ghi, `58` cột bao gồm cả `GK` và metadata thô).
2. **`preprocess.ipynb` (Tiền xử lý trên Jupyter Notebook):**
   * **Input:** `data/players_raw.csv`.
   * **Xử lý:** Loại trùng `player_id`, loại bỏ cầu thủ có `GK` trong `positions`, tùy chọn lọc `MEN_ONLY`, tính `age` từ `birthdate`, tạo `name`, chuẩn hóa tên 29 chỉ số và ép kiểu `int`.
   * **Output:** `data/players_29_attributes.csv` (`15,859` cầu thủ ngoài sân, `40` cột).

---

### Phần 1: TEAM MODEL (`model_pipeline/`)

#### Công đoạn 1.1: Trích xuất đặc trưng lối chơi (`features.py`)
* **Input:** `data/players_29_attributes.csv` và `model_pipeline/config.py`.
* **Quy trình xử lý:**
  1. Đọc dữ liệu sạch, đặt lại `row_idx` liên tục từ `0` đến `N - 1`.
  2. **Tạo vector lối chơi (`style_matrix`):** Chuẩn hóa theo hàng (**Row-wise Z-score Normalization**) trên 29 cột chỉ số kỹ năng để loại bỏ sự chi phối của biên độ `overall` mà vẫn giữ nguyên cấu trúc điểm mạnh/điểm yếu của từng cầu thủ:
     $$\tilde{x}_{i,j} = \frac{x_{i,j} - \mu_i}{\sigma_i + \epsilon}$$
* **Output:** `data/style_matrix.npy`, `artifacts/style_config.json`.

#### Công đoạn 1.2: Huấn luyện & Đánh giá K-Means 2 tầng (`train_kmeans.py`)
* **Input:** `data/players_29_attributes.csv`, `data/style_matrix.npy`, dải số cụm Tầng 1 $K_1 \in [6, 12]$, Tầng 2 $k_2 \in [2, 4]$, `MIN_SUBCLUSTER_SIZE = 150` và `random_state = 42`.
* **Quy trình xử lý (2-Tier Hierarchical K-Means):**
  1. **Tầng 1 (Đại nhóm lối chơi nền tảng):** Tính Inertia và Silhouette Score cho từng $K_1 \in [6, 12]$ trên `style_matrix.npy` (Row-wise Z-score) → chọn $K_1 = 6$ (Silhouette = `0.1689`).
  2. **Tầng 2 (Playstyle chi tiết bên trong từng nhóm):** Với mỗi cụm tầng 1 $c \in \{0..K_1-1\}$:
     * Chuẩn hóa tiếp **theo cột (`StandardScaler` nội cụm)** trên các vector thuộc cụm $c$ để triệt tiêu điểm chung của nhóm và làm nổi bật các chỉ số tạo sự khác biệt:
       $$z_{i,j}^{(c)} = \frac{\tilde{x}_{i,j} - \mu_{c,j}}{\sigma_{c,j} + \epsilon}$$
     * Đánh giá $k_2 \in [2, 4]$ theo Silhouette nội cụm (ràng buộc mỗi cụm con $\ge 150$ cầu thủ) và huấn luyện `KMeans` con.
  3. Đặt tên `style_label` khách quan trực tiếp từ 3 chỉ số nổi bật nhất của tâm cụm nội bộ (kèm vị trí phổ biến và Top 5 cầu thủ `overall` cao nhất).
  4. Gắn `row_idx`, `style_cluster` (`0..11`), `style_label`, `cluster_distance` (tính theo khoảng cách Euclidean trên `style_matrix` tới trung bình cụm) vào bảng dữ liệu.
* **Output:**
  * `data/players_clustered.parquet` (`14,412 × 44`)
  * `artifacts/kmeans_model.joblib` (gồm `tier1` và `tier2`)
  * `artifacts/cluster_profiles.json` (`12` cụm lối chơi chi tiết, có thêm `parent_cluster`)

---

### Phần 2: TEAM SYSTEM (`system_app/`)

#### Công đoạn 2.1: Bộ máy Tìm kiếm, Lọc động & Xếp hạng (`matcher.py`)
* **Input (mỗi khi người dùng chọn cầu thủ hoặc thay đổi filter):**
  * `target_player_id` (`str`): ID cầu thủ mục tiêu.
  * `top_n` (`int`, mặc định `10`): Số lượng cầu thủ tương đồng cần trả về.
  * `filters` (`dict` — có thể cập nhật lại nhiều lần):
    * `positions` (`list[str] | None`): Lọc các cầu thủ chơi được ít nhất một trong các vị trí chọn (VD: `["CM", "CDM"]`).
    * `min_age` (`int | None`), `max_age` (`int | None`): Khoảng tuổi.
    * `min_overall` (`int | None`), `max_overall` (`int | None`): Khoảng điểm đánh giá tổng quát.
    * `genders` (`list[str] | None`): Lọc `"Men's Football"` / `"Women's Football"`.
    * `teams` (`list[str] | None`), `leagues` (`list[str] | None`), `nationalities` (`list[str] | None`): Bộ lọc bổ sung tùy chọn.
    * `same_cluster_only` (`bool`, mặc định `True`): Chỉ tìm trong cùng `style_cluster` với cầu thủ mục tiêu hay cho phép mở rộng sang các cụm khác.
  * `overall_weight` (`float`, mặc định `0.2`, trong khoảng `[0.0, 1.0]`): Trọng số cân bằng giữa độ khớp lối chơi và độ gần về `overall`.
* **Quy trình xử lý:**
  1. Truy xuất thông tin và `target_vec = style_matrix[target_row_idx]` của cầu thủ mục tiêu.
  2. Lọc tập ứng viên trên `players_clustered.parquet` theo toàn bộ điều kiện trong `filters` (luôn loại trừ chính `target_player_id`).
  3. Tính khoảng cách lối chơi $D_{\text{style}} = \|\tilde{\mathbf{x}}_{\text{cand}} - \tilde{\mathbf{x}}_{\text{target}}\|_2$ và độ lệch đẳng cấp $D_{\text{ovr}} = |\text{overall}_{\text{cand}} - \text{overall}_{\text{target}}| / 20$.
  4. Tổng hợp điểm tương đồng:
     $$D_{\text{total}} = (1 - w) \cdot D_{\text{style}} + w \cdot D_{\text{ovr}}, \qquad \text{similarity\_score} = \frac{1}{1 + D_{\text{total}}}$$
  5. Sắp xếp giảm dần theo `similarity_score` và trả về `top_n` cầu thủ đứng đầu.
* **Output (trả về cho UI):**
  * `target_player` (`dict`): Thông tin đầy đủ + cụm lối chơi + 29 chỉ số của cầu thủ mục tiêu.
  * `total_matched` (`int`): Tổng số cầu thủ thỏa mãn bộ lọc trước khi cắt `top_n`.
  * `results` (`list[dict]`): Danh sách tối đa `top_n` cầu thủ gồm metadata (tên, `photo_url`, tuổi, vị trí, CLB, giải đấu, `overall`), `style_cluster`, `style_label`, `similarity_score`, `overall_diff`, và 29 chỉ số chi tiết.

#### Công đoạn 2.2: Giao diện người dùng & Tương tác lọc lặp lại (`app.py`)
* **Input:** Kết quả từ `matcher.py` và thao tác người dùng (tìm cầu thủ, kéo thanh trượt tuổi/`overall`, chọn vị trí, giới tính, giải đấu, đổi `top_n`, bấm Reset filter).
* **Quy trình xử lý:**
  1. Nạp dữ liệu từ `Data Contract` một lần duy nhất vào cache khi khởi động ứng dụng.
  2. Giữ cố định trạng thái `target_player_id` khi người dùng thay đổi các điều kiện lọc; mỗi lần filter thay đổi, gọi lại hàm truy vấn trong `matcher.py` và cập nhật bảng kết quả ngay lập tức.
  3. Khi người dùng chọn một cầu thủ bất kỳ trong danh sách kết quả, hiển thị bảng chi tiết 29 chỉ số và biểu đồ đối chiếu (Radar / Bar chart) với cầu thủ mục tiêu.
* **Output:** Giao diện trực quan gồm 3 khu vực chính:
  * **Khu vực 1 — Hồ sơ Cầu thủ mục tiêu:** Ảnh (`photo_url`), tên, tuổi, vị trí, CLB, giải đấu, `overall`, tên cụm lối chơi (`style_label`), mô tả cụm.
  * **Khu vực 2 — Thanh Bộ lọc động (Re-filter Panel):** Tinh chỉnh lại tuổi, `overall`, vị trí, giới tính, giải đấu, chế độ cùng cụm và Top $N$ liên tục.
  * **Khu vực 3 — Danh sách Top $N$ Tương đồng & Chi tiết Chỉ số:** Bảng xếp hạng kèm độ tương đồng (`%`), và khung xem chi tiết / so sánh 29 chỉ số giữa cầu thủ mục tiêu với ứng viên được chọn.

---

## 5. Checklist Đồng bộ & Kiểm thử Tích hợp (2 Team)

* [x] **Giai đoạn 0 hoàn tất:** Đã thu thập `data/players_raw.csv` (`17,873` dòng) và chạy `data_crawl_preprocess/preprocess.ipynb` xuất `data/players_29_attributes.csv` (`14,412` cầu thủ nam ngoài sân, đủ 29 chỉ số).
* [x] **Team Model hoàn tất (`K-Means 2 tầng` → `12` cụm):** Đã xuất `data/players_clustered.parquet`, `data/style_matrix.npy`, `artifacts/kmeans_model.joblib`, `artifacts/style_config.json`, `artifacts/cluster_profiles.json`.
* [x] **Khớp số dòng & Index:** `len(players_clustered) == style_matrix.shape[0] == 14412` và cột `row_idx` chạy liên tục `0..14411`.
* [x] **Sạch thủ môn:** Không còn bản ghi nào chứa `"GK"` trong `positions` của `players_clustered.parquet`.
* [ ] **Kiểu dữ liệu lọc sạch:** `age`, `overall` và 29 cột chỉ số đều ở dạng số nguyên sạch (không chứa `NaN`) để bộ lọc khoảng (`min` – `max`) hoạt động chính xác.
* [ ] **Tốc độ lọc lại:** Thay đổi bộ lọc trên UI phản hồi dưới `100ms` mà không gọi lại quá trình huấn luyện `KMeans`.
