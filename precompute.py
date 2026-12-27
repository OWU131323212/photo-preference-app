# -*- coding: utf-8 -*-
"""
前処理スクリプト: images/ 内の全画像をCLIPで処理し、features.json に保存する。

保存する内容:
1. 10属性スコア(モデルの比較とレーダーチャートに使う)
   各属性スコア = cos類似度(画像, 正例プロンプト) - cos類似度(画像, 負例プロンプト)
   を全画像で平均0・標準偏差1に標準化したもの
2. PCA特徴: CLIPの画像埋め込み(512次元)を主成分分析(PCA)で最大50次元に圧縮。
   先頭から10/20/50個を取れば、10次元・20次元・50次元のモデルになる
3. 学習用/評価用の分割: カテゴリ(ファイル名の先頭「番号_カテゴリ名_」)ごとに
   学習用60%・評価用40%に分ける(乱数シード固定で毎回同じ分割になる)

実行方法: python precompute.py
"""

import json
import os
import random
import sys
from collections import defaultdict

import numpy as np
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

# 画像フォルダと出力ファイル
IMAGES_DIR = "images"
OUTPUT_FILE = "features.json"

# 対応する画像拡張子
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

# 10属性の定義: (属性名, 正例プロンプト, 負例プロンプト)
ATTRIBUTES = [
    ("明るい",        "a bright photo",                             "a dark photo"),
    ("暖色系",        "a photo with warm colors",                   "a photo with cold colors"),
    ("彩度が高い",    "a vivid colorful photo",                     "a muted desaturated photo"),
    ("余白が多い",    "a minimal photo with lots of empty space",   "a busy cluttered photo"),
    ("自然",          "a photo of nature",                          "a photo of man-made objects"),
    ("人物",          "a photo of people",                          "a photo without people"),
    ("静かな雰囲気",  "a calm quiet photo",                         "an energetic dynamic photo"),
    ("ノスタルジック","a nostalgic vintage photo",                  "a modern contemporary photo"),
    ("都会的",        "an urban city photo",                        "a rural countryside photo"),
    ("接写",          "a close-up photo",                           "a wide landscape photo"),
]

MODEL_NAME = "openai/clip-vit-base-patch32"

PCA_MAX_DIM = 50    # PCAで残す最大の次元数(10/20/50次元の比較用)
TRAIN_RATIO = 0.6   # 学習用に回す割合(残りは評価用)
SPLIT_SEED = 42     # 分割の乱数シード(固定して再現できるようにする)


def category_of(fname):
    """ファイル名「01_beach_xxxx.jpg」からカテゴリ「01_beach」を取り出す"""
    parts = fname.split("_")
    return "_".join(parts[:2]) if len(parts) >= 3 else "all"


def split_train_eval(files):
    """カテゴリごとに同じ割合で学習用/評価用に分ける"""
    by_cat = defaultdict(list)
    for f in files:
        by_cat[category_of(f)].append(f)
    rng = random.Random(SPLIT_SEED)
    split = {}
    for cat in sorted(by_cat):
        lst = sorted(by_cat[cat])
        rng.shuffle(lst)
        n_train = round(len(lst) * TRAIN_RATIO)
        for i, f in enumerate(lst):
            split[f] = "train" if i < n_train else "eval"
    return split


def pca(embeddings, max_dim):
    """
    主成分分析(PCA): データのばらつきが大きい方向から順に軸を取り直し、次元を減らす。
    先頭の軸ほど画像の違いをよく表す。戻り値は (画像数, 次元数) の座標と各軸の寄与率。
    """
    centered = embeddings - embeddings.mean(axis=0)
    _, s, vt = np.linalg.svd(centered, full_matrices=False)
    dim = min(max_dim, len(embeddings) - 1)  # PCAは「画像数-1」次元までしか作れない
    coords = centered @ vt[:dim].T
    coords = coords / coords[:, 0].std()     # 第1軸の標準偏差が1になるよう全体を拡大縮小(軸間の比率は保つ)
    explained = (s ** 2) / (s ** 2).sum()    # 各軸が全体のばらつきの何割を説明するか
    return coords, explained[:dim]


def to_tensor(features):
    """get_text_features / get_image_features の戻り値からテンソルを取り出す。
    transformers 4.x は生テンソル、5.x は pooler_output 付きオブジェクトを返すため両対応する。
    """
    return features if isinstance(features, torch.Tensor) else features.pooler_output


def main():
    # 画像ファイルの一覧を取得
    if not os.path.isdir(IMAGES_DIR):
        print(f"エラー: {IMAGES_DIR}/ フォルダが見つかりません", file=sys.stderr)
        sys.exit(1)

    files = sorted(
        f for f in os.listdir(IMAGES_DIR)
        if os.path.splitext(f)[1].lower() in IMAGE_EXTS
    )
    if not files:
        print(f"エラー: {IMAGES_DIR}/ に画像がありません", file=sys.stderr)
        sys.exit(1)

    print(f"{len(files)} 枚の画像を処理します")

    # CLIPモデルの読み込み(CPUで実行)
    print(f"CLIPモデルを読み込み中: {MODEL_NAME}")
    device = "cpu"
    model = CLIPModel.from_pretrained(MODEL_NAME).to(device)
    processor = CLIPProcessor.from_pretrained(MODEL_NAME)
    model.eval()

    # ---- テキスト埋め込みの計算(正例・負例プロンプト) ----
    pos_prompts = [a[1] for a in ATTRIBUTES]
    neg_prompts = [a[2] for a in ATTRIBUTES]
    all_prompts = pos_prompts + neg_prompts

    with torch.no_grad():
        text_inputs = processor(text=all_prompts, return_tensors="pt", padding=True)
        text_emb = to_tensor(model.get_text_features(**text_inputs))
        # コサイン類似度計算のためL2正規化しておく
        text_emb = text_emb / text_emb.norm(dim=-1, keepdim=True)

    n_attr = len(ATTRIBUTES)
    pos_emb = text_emb[:n_attr]        # 正例プロンプトの埋め込み (10, 512)
    neg_emb = text_emb[n_attr:]        # 負例プロンプトの埋め込み (10, 512)

    # ---- 各画像の埋め込みと属性スコアの計算 ----
    scores = []  # (画像数, 10) のスコア行列
    embeddings = []  # (画像数, 512) のCLIP埋め込み
    valid_files = []
    for i, fname in enumerate(files):
        path = os.path.join(IMAGES_DIR, fname)
        try:
            image = Image.open(path).convert("RGB")
        except Exception as e:
            print(f"スキップ(読み込み失敗): {fname} ({e})")
            continue

        with torch.no_grad():
            img_inputs = processor(images=image, return_tensors="pt")
            img_emb = to_tensor(model.get_image_features(**img_inputs))
            img_emb = img_emb / img_emb.norm(dim=-1, keepdim=True)  # (1, 512)

            # 類似度差 = 正例との類似度 - 負例との類似度 (10次元)
            sim_pos = (img_emb @ pos_emb.T).squeeze(0)
            sim_neg = (img_emb @ neg_emb.T).squeeze(0)
            score = (sim_pos - sim_neg).numpy()

        scores.append(score)
        embeddings.append(img_emb.squeeze(0).numpy())
        valid_files.append(fname)
        print(f"  [{i + 1}/{len(files)}] {fname}")

    if not scores:
        print("エラー: 有効な画像がありませんでした", file=sys.stderr)
        sys.exit(1)

    scores = np.array(scores)  # (画像数, 10)

    # ---- 標準化: 各属性を全画像で平均0・標準偏差1にする ----
    mean = scores.mean(axis=0)
    std = scores.std(axis=0)
    std[std < 1e-8] = 1.0  # 全画像で同値の属性はゼロ除算を避ける
    scores_z = (scores - mean) / std

    # ---- PCA: 512次元 → 最大50次元 ----
    coords, explained = pca(np.array(embeddings), PCA_MAX_DIM)
    for d in (10, 20, 50):
        if d <= len(explained):
            print(f"PCA {d}次元: 元の情報(ばらつき)の {explained[:d].sum() * 100:.1f}% を保持")

    # ---- 学習用/評価用の分割 ----
    split = split_train_eval(valid_files)
    n_train = sum(1 for v in split.values() if v == "train")
    print(f"分割: 学習用 {n_train} 枚 / 評価用 {len(split) - n_train} 枚")

    # ---- features.json に保存 ----
    result = {
        "attributes": [a[0] for a in ATTRIBUTES],  # 属性名(表示用)
        "features": {
            fname: [round(float(v), 4) for v in vec]
            for fname, vec in zip(valid_files, scores_z)
        },
        "pca": {
            fname: [round(float(v), 4) for v in vec]
            for fname, vec in zip(valid_files, coords)
        },
        "pca_explained": [round(float(v), 5) for v in explained],
        "split": split,
    }
    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    print(f"\n完了: {len(valid_files)} 枚のスコアを {OUTPUT_FILE} に保存しました")


if __name__ == "__main__":
    main()
