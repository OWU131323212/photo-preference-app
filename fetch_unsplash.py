# -*- coding: utf-8 -*-
"""
Unsplash API から写真をダウンロードして images/ に保存するスクリプト。
4ジャンル × 見た目のスタイル5種類 × 5枚 = 100枚の固定データセットを作る。
ファイル名は「カテゴリ番号_ジャンル-スタイル_写真ID.jpg」(例: 01_landscape-bright_xxxx.jpg)とし、
precompute.py がカテゴリ(ジャンル×スタイル)ごとに学習用/評価用を同じ割合で分けられるようにする。
撮影者のクレジットは credits.json に保存し、画面に表示する(Unsplashの利用規約)。
取得した写真ID一覧は photos.json に保存する(同じデータセットを再現するための記録)。

実行方法(PowerShell):
    python fetch_unsplash.py
    (一度取得したら写真は固定。全部取り直す場合のみ python fetch_unsplash.py --force)
    (CATEGORIES を一部書き換えた場合: python fetch_unsplash.py --update
     → 変わったカテゴリの写真だけ取り直し、他の写真はそのまま残す)
    python precompute.py   # ダウンロード後に必ず再実行

既存の images/ 内の画像は images_old/ に退避される。
"""

import json
import os
import shutil
import sys
import urllib.error
import urllib.parse
import urllib.request

from dotenv import load_dotenv

load_dotenv()

IMAGES_DIR = "images"
BACKUP_DIR = "images_old"
CREDITS_FILE = "credits.json"
PHOTOS_FILE = "photos.json"
API = "https://api.unsplash.com"
UTM = "utm_source=photo_preference_prototype&utm_medium=referral"

PHOTOS_PER_CATEGORY = 5   # 1カテゴリ(ジャンル×スタイル)あたりの枚数(20カテゴリ × 5枚 = 100枚)
SEARCH_PER_PAGE = 12      # 他カテゴリとの重複を除いても5枚残るよう、少し多めに検索する

GENRES = [  # (ジャンル名, 検索キーワード)
    ("landscape",  "landscape"),
    ("street",     "city street"),
    ("interior",   "interior room"),
    ("stilllife",  "still life"),
]
STYLES = [  # (スタイル名, 検索キーワード)
    ("bright",   "bright airy"),
    ("dark",     "dark moody"),
    ("vivid",    "vibrant colorful"),
    ("pastel",   "soft pastel muted"),
    ("minimal",  "minimal simple"),
]
# カテゴリ: (カテゴリ名「ジャンル-スタイル」, 検索キーワード「スタイル ジャンル」)
CATEGORIES = [(f"{g}-{st}", f"{sq} {gq}") for g, gq in GENRES for st, sq in STYLES]


def api_get(path, key, params=None):
    url = f"{API}{path}"
    if params:
        url += "?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(url, headers={
        "Authorization": f"Client-ID {key}",
        "Accept-Version": "v1",
    })
    with urllib.request.urlopen(req, timeout=30) as res:
        return json.load(res)


def backup_existing(keep=frozenset()):
    """既存の画像を images_old/ に退避する(keep に含まれるファイルは残す)"""
    if not os.path.isdir(IMAGES_DIR):
        os.makedirs(IMAGES_DIR)
        return
    files = [f for f in os.listdir(IMAGES_DIR) if f not in keep]
    if not files:
        return
    os.makedirs(BACKUP_DIR, exist_ok=True)
    for f in files:
        shutil.move(os.path.join(IMAGES_DIR, f), os.path.join(BACKUP_DIR, f))
    print(f"既存の {len(files)} 枚を {BACKUP_DIR}/ に退避しました")


def main():
    update = "--update" in sys.argv
    # 取得済みなら、--force か --update を付けない限り取得し直さない
    if os.path.exists(PHOTOS_FILE) and "--force" not in sys.argv and not update:
        print(f"写真データセットは取得済みです({PHOTOS_FILE} があります)。", file=sys.stderr)
        print("写真は固定して使うため、取得し直しません。全部取り直す場合は --force、"
              "変更したカテゴリだけ取り直す場合は --update を付けて実行してください。", file=sys.stderr)
        sys.exit(1)

    # --update: 番号・カテゴリ名・検索キーワードが変わっていないカテゴリの写真はそのまま残す
    kept, kept_credits = [], {}
    if update:
        with open(PHOTOS_FILE, encoding="utf-8") as f:
            old_list = json.load(f)
        with open(CREDITS_FILE, encoding="utf-8") as f:
            old_credits = json.load(f)
        wanted = {(f"{ci:02d}_{cat}_", q) for ci, (cat, q) in enumerate(CATEGORIES, 1)}
        for e in old_list:
            prefix = e["file"][:len(e["file"]) - len(e["id"]) - len(".jpg")]
            if (prefix, e["query"]) in wanted and os.path.exists(os.path.join(IMAGES_DIR, e["file"])):
                kept.append(e)
                kept_credits[e["file"]] = old_credits.get(e["file"])
        print(f"変更のないカテゴリの写真 {len(kept)} 枚はそのまま使います")
    kept_ids = {e["id"] for e in kept}
    kept_files = {e["file"] for e in kept}
    done_cats = {e["file"][:3] for e in kept}  # 写真が残っているカテゴリ番号("01_" など)

    key = os.environ.get("UNSPLASH_ACCESS_KEY")
    if not key:
        print("エラー: 環境変数 UNSPLASH_ACCESS_KEY を設定してください", file=sys.stderr)
        sys.exit(1)

    # 先に検索して写真リストを確定させる(失敗時に既存画像を消さないため)
    photos = {}  # 写真ID → (ファイル名, APIの写真データ, カテゴリ名, 検索キーワード)
    for ci, (cat, q) in enumerate(CATEGORIES, 1):
        if f"{ci:02d}_" in done_cats:
            continue
        try:
            data = api_get("/search/photos", key, {
                "query": q, "per_page": SEARCH_PER_PAGE, "orientation": "landscape",
                "content_filter": "high",
            })
        except urllib.error.HTTPError as e:
            print(f"エラー: 検索失敗 '{q}' ({e.code} {e.reason})", file=sys.stderr)
            sys.exit(1)
        n = 0
        for p in data["results"]:
            if p["id"] in photos or p["id"] in kept_ids:  # 他カテゴリと重複した写真は使わない
                continue
            photos[p["id"]] = (f"{ci:02d}_{cat}_{p['id']}.jpg", p, cat, q)
            n += 1
            if n >= PHOTOS_PER_CATEGORY:
                break
        print(f"検索: {q} → {n} 枚")
        if n < PHOTOS_PER_CATEGORY:
            print(f"  警告: {cat} は {n} 枚しか集まりませんでした")

    print(f"\n{len(photos)} 枚をダウンロードします")
    backup_existing(keep=kept_files)

    credits = dict(kept_credits)
    photo_list = list(kept)  # 再現用の記録
    track = True  # ダウンロード計測(download_location)の呼び出し可否
    for i, (pid, (fname, p, cat, q)) in enumerate(photos.items(), 1):
        # 幅800pxのJPEGで取得(CLIP処理・表示には十分)
        img_url = p["urls"]["raw"] + "&w=800&q=80&fm=jpg&fit=max"
        try:
            urllib.request.urlretrieve(img_url, os.path.join(IMAGES_DIR, fname))
        except Exception as e:
            print(f"  スキップ: {pid} ({e})")
            continue

        # Unsplash APIガイドライン: ダウンロード時に download_location を叩く
        # (リクエスト上限に達したら以降は省略)
        if track:
            try:
                api_get(urllib.parse.urlparse(p["links"]["download_location"]).path, key)
            except urllib.error.HTTPError as e:
                if e.code in (403, 429):
                    print("  (レート上限のため以降のダウンロード計測を省略)")
                    track = False

        user = p["user"]
        credits[fname] = {
            "name": user["name"],
            "profile": f"{user['links']['html']}?{UTM}",
            "photo": f"{p['links']['html']}?{UTM}",
        }
        photo_list.append({"file": fname, "id": pid, "category": cat, "query": q})
        print(f"  [{i}/{len(photos)}] {fname}  by {user['name']}")

    photo_list.sort(key=lambda e: e["file"])
    with open(CREDITS_FILE, "w", encoding="utf-8") as f:
        json.dump(credits, f, ensure_ascii=False, indent=2)
    with open(PHOTOS_FILE, "w", encoding="utf-8") as f:
        json.dump(photo_list, f, ensure_ascii=False, indent=2)

    print(f"\n完了: images/ の写真は合計 {len(photo_list)} 枚です")
    print("次に python precompute.py を実行してスコアを再計算してください")


if __name__ == "__main__":
    main()
