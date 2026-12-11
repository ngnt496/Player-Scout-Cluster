"""
EA Sports FC Raw Data Scraper (drop-api.ea.com)
-----------------------------------------------
Thu thập dữ liệu thô toàn bộ cầu thủ từ backend API của https://www.ea.com/games/ea-sports-fc/ratings 
và lưu ra data/players_raw.csv để phục vụ bước tiền xử lý.

Chạy từ thư mục gốc Project:
  python data_crawl_preprocess/ea_ratings_scraper.py
"""

import argparse
import os
import random
import time

import pandas as pd
import requests

API_URL = "https://drop-api.ea.com/rating/ea-sports-fc"
RAW_FILE = "data/players_raw.csv"
PAGE_SIZE = 100
DELAY = (0.2, 0.5)
MAX_RETRIES = 5


def fetch_page(session, offset, limit=PAGE_SIZE):
    """Gọi API phân trang với retry + backoff."""
    params = {"locale": "en", "offset": offset, "limit": limit}
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            r = session.get(API_URL, params=params, timeout=20)
            if r.status_code == 200:
                return r.json()
            if r.status_code in (429, 500, 502, 503, 504):
                wait = 5 * attempt
                print(f"  [!] HTTP {r.status_code} tại offset={offset}, chờ {wait}s...")
                time.sleep(wait)
                continue
            r.raise_for_status()
        except requests.RequestException as e:
            wait = 3 * attempt
            print(f"  [!] Lỗi mạng tại offset={offset}: {e} -> thử lại sau {wait}s")
            time.sleep(wait)
    raise RuntimeError(f"Không thể tải dữ liệu tại offset={offset} sau {MAX_RETRIES} lần thử")


def flatten_raw_player(item):
    """Làm phẳng bản ghi JSON thô từ EA API."""
    pos_obj = item.get("position") or {}
    main_pos = pos_obj.get("shortLabel", "")
    alt_pos = [p.get("shortLabel", "") for p in (item.get("alternatePositions") or []) if p.get("shortLabel")]
    positions = " ".join(dict.fromkeys([p for p in [main_pos, *alt_pos] if p]))

    row = {
        "player_id": str(item.get("id", "")),
        "first_name": item.get("firstName") or "",
        "last_name": item.get("lastName") or "",
        "common_name": item.get("commonName") or "",
        "positions": positions,
        "primary_position": main_pos,
        "birthdate": item.get("birthdate") or "",
        "height_cm": item.get("height"),
        "weight_kg": item.get("weight"),
        "preferred_foot": item.get("preferredFoot"),
        "weak_foot": item.get("weakFootAbility"),
        "skill_moves": item.get("skillMoves"),
        "overall": item.get("overallRating"),
        "gender": (item.get("gender") or {}).get("label", ""),
        "nationality": (item.get("nationality") or {}).get("label", ""),
        "league": item.get("leagueName") or "",
        "team": (item.get("team") or {}).get("label", ""),
        "photo_url": item.get("avatarUrl") or "",
    }

    for stat_key, stat_obj in (item.get("stats") or {}).items():
        row[stat_key] = stat_obj.get("value") if isinstance(stat_obj, dict) else stat_obj
    return row


def main():
    parser = argparse.ArgumentParser(description="Crawl raw EA Sports FC player ratings")
    parser.add_argument("--out", default=RAW_FILE, help="Đường dẫn file CSV thô đầu ra")
    args = parser.parse_args()

    session = requests.Session()
    session.headers.update({
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                      "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
        "Accept": "application/json",
    })

    first = fetch_page(session, offset=0)
    total = int(first.get("totalItems") or 0)
    print(f"[i] Tổng số cầu thủ trên EA API: {total}")

    rows = []
    offset = 0
    data = first

    while True:
        items = data.get("items") or []
        if not items:
            break
        rows.extend(flatten_raw_player(item) for item in items)

        offset += len(items)
        print(f"  Đã tải {min(offset, total):>6}/{total} bản ghi thô")
        if offset >= total:
            break

        time.sleep(random.uniform(*DELAY))
        data = fetch_page(session, offset=offset)

    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    df.to_csv(args.out, index=False, encoding="utf-8-sig")
    print(f"[✓] Đã lưu {len(df)} dòng dữ liệu thô -> {args.out}")


if __name__ == "__main__":
    main()
