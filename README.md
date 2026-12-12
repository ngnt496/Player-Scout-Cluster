# ⚽ Player Scout Style Lab

Hệ thống **Phân cụm Lối chơi & Gợi ý Cầu thủ Tương đồng** dựa trên **29 chỉ số kỹ năng chi tiết** của cầu thủ bóng đá ngoài sân (loại trừ Thủ môn `GK`) trong EA Sports FC.

---

## 1. Nguồn dữ liệu & Lý do lựa chọn

- **Nguồn dữ liệu:** Backend API chính thức của trang tra cứu chỉ số EA Sports FC (`https://drop-api.ea.com/rating/ea-sports-fc`), thu thập bằng [ea_ratings_scraper.py](data_crawl_preprocess/ea_ratings_scraper.py) và lưu thô tại `data/players_raw.csv` (**`17,873`** cầu thủ, **`58`** cột).
- **Lý do chọn nguồn này:**
  - Các trang cộng đồng như SoFIFA và FUTWIZ hiện chặn request tự động bằng Cloudflare (`HTTP 403`).
  - API của EA trả về JSON trực tiếp (`HTTP 200`), chứa **chỉ số gốc (Career Mode / Kick-Off)** — mỗi cầu thủ chỉ có **1 bản ghi duy nhất** (không bị nhân bản hàng chục thẻ promo như Ultimate Team) và có đầy đủ **29 chỉ số chi tiết** kèm ảnh chân dung (`photo_url`).

---

## 2. Tiền xử lý dữ liệu (`data_crawl_preprocess/preprocess.ipynb`)

Từ `data/players_raw.csv` (`17,873 × 58`), notebook [preprocess.ipynb](data_crawl_preprocess/preprocess.ipynb) thực hiện:
1. **Loại trùng & lọc đối tượng:**
   - Xóa bản ghi trùng `player_id`.
   - Loại bỏ `2,014` thủ môn (`GK`) vì bộ chỉ số thủ môn khác hoàn toàn cầu thủ ngoài sân.
   - Lọc cầu thủ nam (`MEN_ONLY = True`) → còn **`14,412` cầu thủ nam ngoài sân**.
2. **Chọn đặc trưng & tránh đa cộng tuyến:**
   - Giữ **`29` chỉ số kỹ năng chi tiết** (`crossing` → `sliding_tackle`).
   - Loại bỏ `5` chỉ số thủ môn (`gk*`) và `6` chỉ số tổng hợp (`pac`, `sho`, `pas`, `dri`, `def`, `phy`) vì đây là trung bình có trọng số của 29 chỉ số chi tiết (tránh lặp thông tin khi phân cụm).
3. **Chuẩn hóa metadata:**
   - Tính `age` từ `birthdate`, gộp `first_name`/`last_name`/`common_name` thành `name`.
   - Điền giá trị mặc định cho các trường rỗng (`team → "Free Agent"`, `league → "Unknown"`, `nationality → "Unknown"`).
   - Xuất ra `data/players_29_attributes.csv` (**`14,412 × 40`**: `11` metadata + `29` chỉ số).

---

## 3. Phương pháp Mô hình & Lý do các Quyết định (`model_pipeline/`)

### Bước 1: Chuẩn hóa theo hàng (Row-wise Z-score Normalization)
Trong [features.py](model_pipeline/features.py), mỗi cầu thủ $i$ được chuẩn hóa trên chính 29 chỉ số của bản thân:
$$\tilde{x}_{i,j} = \frac{x_{i,j} - \mu_i}{\sigma_i + \epsilon}$$
- **Lý do:** Nếu dùng điểm thô hoặc chỉ chuẩn hóa theo cột, cầu thủ `overall 90` và cầu thủ `overall 65` có cùng kiểu đá sẽ bị đẩy ra xa nhau → mô hình bị biến thành gom cụm theo **"giỏi vs yếu"**. Chuẩn hóa theo hàng loại bỏ biên độ `overall`, chỉ giữ lại **khuôn dạng điểm mạnh/điểm yếu** của từng cầu thủ (`data/style_matrix.npy`).

### Bước 2: Phân cụm K-Means 2 tầng (Hierarchical K-Means)
Trong [train_kmeans.py](model_pipeline/train_kmeans.py):
- **Tầng 1 (`K1 = 6` đại nhóm lối chơi nền tảng):**
  - Đánh giá toàn diện `K1 = 2..12` bằng **Elbow (Inertia)**, **Silhouette**, **Davies-Bouldin**, **Calinski-Harabasz** và độ ổn định **ARI** qua 4 random seeds (`ARI = 0.9940`).
  - **Lý do chọn `K1 = 6`:** `K=2, 3` chỉ chia thô Công–Thủ; `K=5` gộp chung `1,004 RB + 979 LB` với `897 CM + 452 CDM` vào một cụm; **`K=6`** là điểm gãy Elbow (`-4.7%` Inertia) và là điểm đầu tiên tách rạch ròi 6 đại nhóm vai trò (xem biểu đồ `artifacts/k1_evaluation.png`).
- **Tầng 2 (`StandardScaler` nội cụm + K-Means con → `12` cụm chi tiết):**
  - Bên trong mỗi cụm Tầng 1, chuẩn hóa tiếp **theo cột** để triệt tiêu đặc điểm chung của nhóm (VD: mọi `CB` đều cao về phòng ngự), làm nổi bật các chỉ số tạo sự khác biệt rồi chạy K-Means con ($k_2 \in [2, 4]$).
  - Tên cụm được sinh **khách quan từ 3 chỉ số nổi bật nhất của tâm cụm nội bộ** (không dùng rule viết cứng).

---

## 4. Kết quả đạt được

Hệ thống tách thành **12 cụm lối chơi chi tiết** (chi tiết trong `artifacts/cluster_profiles.json`), ví dụ:
- **Nhóm Hậu vệ biên (`RB/LB`):** tách thành nhóm thiên về *Standing Tackle · Interceptions · Sliding Tackle* (`1,653` người: Koundé, Nuno Mendes) và nhóm *Acceleration · Sprint Speed · Long Shots* (`1,242` người: Alphonso Davies, Theo Hernández).
- **Nhóm Tiền đạo (`ST/LM/CAM`):** tách thành nhóm *Acceleration · Sprint Speed · Agility* (`1,184` người: Luis Díaz, Rafael Leão) và nhóm *Positioning · Finishing · Heading Accuracy* (`1,279` người: Mbappé, Haaland, Harry Kane).
- **Nhóm Trung vệ (`CB/CDM`):** tách thành nhóm *Agility · Acceleration · Dribbling* (`1,202` người: Ben White, Zakaria) và nhóm *Defensive Awareness · Standing Tackle · Interceptions* (`2,021` người: Van Dijk, Gabriel).

---

## 5. Giao diện & Hệ thống Tìm kiếm (`system_app/`)

- **Tìm kiếm nhanh không dấu:** Hỗ trợ gõ trực tiếp trong 1 ô (`st.selectbox`), tự động xử lý ký tự đặc biệt (`Ødegaard → odegaard`, `Dembélé → dembele`).
- **Lọc động & Xếp hạng tức thì (`~1–2 ms`):** Lọc theo tuổi, `overall`, vị trí, giải đấu, CLB, quốc tịch, cùng cụm/mở rộng, Top $N$ (phân trang 10 người/trang) và trọng số `overall_weight` ($w$):
  $$D_{\text{total}} = (1 - w) \cdot \|\tilde{\mathbf{x}}_{\text{cand}} - \tilde{\mathbf{x}}_{\text{target}}\|_2 + w \cdot \frac{|\text{OVR}_{\text{cand}} - \text{OVR}_{\text{target}}|}{20}, \quad \text{similarity} = \frac{1}{1 + D_{\text{total}}}$$
- **Đối chiếu trực quan:** Biểu đồ Radar 7 nhóm kỹ năng, biểu đồ cột 29 chỉ số và bảng so sánh chi tiết.

---

## 6. Hướng dẫn cài đặt & chạy

```powershell
# 1. Cài đặt thư viện
pip install -r requirements.txt

# 2. (Tuỳ chọn) Thu thập lại dữ liệu thô từ EA API
python data_crawl_preprocess/ea_ratings_scraper.py

# 3. Huấn luyện K-Means 2 tầng & xuất Data Contract artifacts
python -m model_pipeline.train_kmeans

# 4. Kiểm tra hợp đồng dữ liệu
python -m system_app.validate --root .

# 5. Chạy giao diện web Streamlit
streamlit run streamlit_app.py
```
