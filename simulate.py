# -*- coding: utf-8 -*-
"""
評価者シミュレーション: 好みのルールを決めた「仮想の被験者(シミュレーションユーザー)」に
アプリと同じ質問(学習: 6枚から1枚、評価: 4枚から1枚)を何度も答えさせ、
各モデルの的中率を平均で比べる。

ポイント:
- 仮想被験者の好みは、推定モデルが使っていない情報(画素から直接計算した明るさ・彩度・
  色温度・ごちゃごちゃ度、写真のジャンル)で決める。モデルと同じ特徴で好みを作ると、
  モデルが答えを知っているのと同じになり、実際より当たって見えるため。
- 被験者は気まぐれなし: いつも本当に一番好きな写真を選ぶ(--temperature で気まぐれを戻せる)。
- 本当の好みが分かっているので、推定したレーダーチャートが正しいかも確かめられる。
- 質問の作り方はアプリと同じ server.next_question を使う(1つの質問の写真を同じジャンルでそろえる設定も同じ)
- 学習の質問の出し方を2通り比べる(評価の質問は同じものを使う):
    ランダム        : 学習用写真からランダムに6枚
    適応的な質問選択  : これまでの回答から、答えを聞くと好みの候補を一番絞り込める6枚を選ぶ
                      (server.select_adaptive)

実行方法: python simulate.py            (結果は simulation/ に保存)
         python simulate.py --reps 10  (繰り返し回数を変える。既定は20)
         python simulate.py --mixed-genre   (1つの質問にジャンルを混ぜる)
         python simulate.py --style-model   (比較用に「スタイル名だけモデル」を加える)

集計の内容:
- 情報が完全な場合の的中率の上限を毎回計算する(学習用写真全ての本当の好きさの順位で当てはめる)。
- ペルソナ別に、学習の質問数ごとの的中率を保存し、ランダムと適応的な質問選択の差の95%信頼区間
  (ペルソナを単位とした対応のある t 区間)を出す。
"""

import argparse
import datetime
import json
import os
import random

import numpy as np
from scipy import stats
from PIL import Image, ImageFilter

import server  # 推定モデル・写真の分割・特徴・質問選びはアプリと同じものを使う

PIXEL_CACHE = "pixel_features.json"
OUT_DIR = "simulation"

N_TRAIN_MAX = server.max_questions(server.TRAIN_FILES, server.N_TRAIN_CHOICES)  # 学習の質問は最大で何問出せるか
N_EVAL = server.N_EVAL_TRIALS
METHODS = {"random": "ランダム", "adaptive": "適応的な質問選択"}

PIXEL_NAMES = ["明るさ", "彩度", "暖色度", "ごちゃごちゃ度"]


# ---- 画素から直接計算する特徴(モデルは使っていない情報) ----
def pixel_features(path: str) -> list[float]:
    im = Image.open(path).convert("RGB").resize((128, 96))
    rgb = np.asarray(im, dtype=float) / 255
    hsv = np.asarray(im.convert("HSV"), dtype=float) / 255
    edges = np.asarray(im.convert("L").filter(ImageFilter.FIND_EDGES), dtype=float) / 255
    return [
        float(hsv[..., 2].mean()),                    # 明るさ
        float(hsv[..., 1].mean()),                    # 彩度
        float((rgb[..., 0] - rgb[..., 2]).mean()),    # 暖色度(赤 - 青)
        float(edges.mean()),                          # ごちゃごちゃ度(輪郭の多さ)
    ]


def load_pixel_features() -> dict[str, np.ndarray]:
    """全写真の画素特徴を計算し、全写真で平均0・標準偏差1に標準化する(結果はキャッシュ)"""
    files = sorted(server.SPLIT)
    cache = {}
    if os.path.exists(PIXEL_CACHE):
        with open(PIXEL_CACHE, encoding="utf-8") as f:
            cache = json.load(f)
    if set(cache) != set(files):  # 写真が入れ替わっていたら計算し直す
        cache = {f: pixel_features(os.path.join("images", f)) for f in files}
        with open(PIXEL_CACHE, "w", encoding="utf-8") as f:
            json.dump(cache, f, indent=1)
    X = np.array([cache[f] for f in files])
    X = (X - X.mean(axis=0)) / X.std(axis=0)
    return dict(zip(files, X))


genre_of = server.genre_of  # ファイル名からジャンル名を取り出す(アプリと同じ)


def style_of(f: str) -> str | None:
    """ファイル名「01_landscape-bright_xxxx.jpg」からスタイル名「bright」(写真を集めた検索語)を取り出す"""
    part = f.split("_")[1]
    return part.split("-")[1] if "-" in part else None


def fit_upper_bound(util: dict, feats: dict) -> np.ndarray:
    """
    情報が完全な場合の推定: 学習用写真全ての本当の好きさの順位を与え、
    Plackett-Luceモデル(順位全体の尤度)をアプリと同じ L2正則化・L-BFGS法で当てはめる。
    1位を全体から、2位を残りから…と選んだ「選択の列」として server.estimate_weights に渡す。
    """
    order = sorted(server.TRAIN_FILES, key=util.get, reverse=True)
    trials = [(order[i:], order[i]) for i in range(len(order) - 1)]
    return server.estimate_weights(trials, feats)


def paired_ci(diffs) -> tuple[float, float, float]:
    """差の平均と95%信頼区間(t分布)。diffs はペルソナごとの差"""
    d = np.asarray(diffs, dtype=float)
    m = float(d.mean())
    if len(d) < 2 or d.std(ddof=1) == 0:
        return m, m, m
    h = float(stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d)))
    return m, m - h, m + h


# ---- 仮想被験者(ペルソナ)の定義 ----
def make_personas(rng: random.Random, genres: list[str], n_random: int) -> list[dict]:
    """
    各ペルソナは「画素特徴の重み」と「好きなジャンル」で好みを表す。
    好きさ = Σ 重み × 画素特徴 + (好きなジャンルなら +ボーナス)
    """
    P = lambda name, **w: {"name": name, "pixel": [w.get(k, 0.0) for k in ("b", "s", "w", "e")], "genre": {}}
    personas = [
        P("明るい写真好き", b=1), P("暗い写真好き", b=-1),
        P("鮮やかな写真好き", s=1), P("落ち着いた色好き", s=-1),
        P("暖色好き", w=1), P("寒色好き", w=-1),
        P("シンプル好き", e=-1), P("ごちゃごちゃ好き", e=1),
        P("明るく鮮やか好き", b=0.7, s=0.7),
    ]
    # ジャンルの好み(そのジャンルが写真セットにある場合だけ)
    if "food" in genres:
        p = P("食べ物好き"); p["genre"] = {"food": 1.5}; personas.append(p)
    if "flower" in genres and "landscape" in genres:
        p = P("花と風景好き"); p["genre"] = {"flower": 1.2, "landscape": 1.2}; personas.append(p)
    # ランダムな好みの人(画素特徴の重みをランダムに、ジャンルも1つランダムに好む)
    for i in range(n_random):
        p = P(f"ランダム{i + 1}")
        p["pixel"] = [rng.gauss(0, 1) for _ in PIXEL_NAMES]
        p["genre"] = {rng.choice(genres): abs(rng.gauss(0, 1))}
        personas.append(p)
    return personas


def true_utility(persona: dict, pix: dict, rng: random.Random) -> dict[str, float]:
    """
    ペルソナの本当の好きさ(全写真)。
    同じジャンルの写真どうしで好きさが完全に同点にならないよう、写真ごとの小さな好き嫌い(固定)を足す。
    """
    w = np.array(persona["pixel"])
    return {f: float(pix[f] @ w) + persona["genre"].get(genre_of(f), 0.0) + 0.05 * rng.gauss(0, 1)
            for f in sorted(pix)}


def make_chooser(temperature: float):
    def choose(shown: list[str], util: dict, rng: random.Random) -> str:
        if temperature <= 0:  # 気まぐれなし: いつも一番好きな写真を選ぶ
            return max(shown, key=util.get)
        u = np.array([util[f] for f in shown]) / temperature
        p = np.exp(u - u.max())
        return shown[rng.choices(range(len(shown)), weights=p / p.sum())[0]]
    return choose


def radar_agreement(util, w, feats) -> float:
    """推定したレーダーチャートと、本当の好みから作ったレーダーチャートの一致度(相関係数)"""
    est = np.array(server.radar_profile(w, feats))
    files = list(server.ATTR_FEATURES)
    u = np.array([util[f] for f in files])
    A = np.stack([server.ATTR_FEATURES[f] for f in files])
    true = np.array([np.corrcoef(u, A[:, k])[0, 1] for k in range(A.shape[1])])
    if est.std() < 1e-12:
        return 0.0
    return float(np.corrcoef(est, true)[0, 1])


def run_session(util, models, choose, rng, nprng):
    """
    1セッション分: 評価の質問(共通)を作り、学習の質問を「ランダム」「適応的な質問選択」で出して答えさせ、
    学習の質問数ごとの的中率とレーダーチャートの一致度を返す。
    """
    # 質問の作り方はアプリと同じ server.next_question を使う(ジャンルをそろえる設定も同じ)
    genre_order = [str(g) for g in nprng.permutation(server.GENRES)]
    used_eval, evals = set(), []
    for i in range(N_EVAL):
        shown = server.next_question("eval", i, used_eval, [], genre_order, "random", None, nprng)
        used_eval.update(shown)
        evals.append((shown, choose(shown, util, rng)))

    # ランダムな学習の質問は、全モデル共通で1通り作る
    used_rand, random_questions = set(), []
    for i in range(N_TRAIN_MAX):
        shown = server.next_question("train", i, used_rand, [], genre_order, "random", None, nprng)
        used_rand.update(shown)
        random_questions.append(shown)

    out = {}
    for method in METHODS:
        for key, (_, feats) in models.items():
            train, curve, radar, used = [], [], None, set()
            for k in range(1, N_TRAIN_MAX + 1):
                if method == "random":
                    shown = random_questions[k - 1]
                else:  # 適応的な質問選択: このモデルのこれまでの推定をもとに選ぶ
                    shown = server.next_question("train", k - 1, used, train, genre_order, "adaptive", feats, nprng)
                    used.update(shown)
                train.append((shown, choose(shown, util, rng)))
                w = server.estimate_weights(train, feats)
                curve.append(float(np.mean([server.predict(s, w, feats) == ch for s, ch in evals])))
                if k == server.N_TRAIN_TRIALS:  # アプリと同じ学習5問の時点でレーダーチャートを比べる
                    radar = radar_agreement(util, w, feats)
            out[(method, key)] = (curve, radar)
    ideal = float(np.mean([max(s, key=util.get) == ch for s, ch in evals]))
    return out, ideal, evals


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=20, help="ペルソナごとの繰り返し回数")
    ap.add_argument("--random-personas", type=int, default=10, help="ランダムな好みのペルソナの人数")
    ap.add_argument("--temperature", type=float, default=0.0, help="気まぐれさ(0=気まぐれなし)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--mixed-genre", action="store_true", help="1つの質問の写真のジャンルをそろえない")
    ap.add_argument("--style-model", action="store_true", help="スタイル名だけモデル(比較用)を加える")
    ap.add_argument("--tag", default="", help="結果ファイル名に付ける目印")
    args = ap.parse_args()

    global N_TRAIN_MAX
    if args.mixed_genre:
        server.SAME_GENRE_QUESTION = False
        N_TRAIN_MAX = server.max_questions(server.TRAIN_FILES, server.N_TRAIN_CHOICES)

    rng = random.Random(args.seed)
    nprng = np.random.default_rng(args.seed)
    choose = make_chooser(args.temperature)
    pix = load_pixel_features()
    genres = sorted({genre_of(f) for f in pix})

    # 比較するモデル: アプリと同じ4つ + 「ジャンルだけモデル」(ジャンルしか見ない比較用)
    models = dict(server.MODELS)
    genre_feats = {f: np.array([1.0 if genre_of(f) == g else 0.0 for g in genres]) for f in pix}
    models["genre"] = ("ジャンルだけ（比較用）", genre_feats)
    if args.style_model:
        styles = sorted({style_of(f) for f in pix} - {None})
        if not styles:
            raise SystemExit("ファイル名にスタイル名がないので、スタイル名だけモデルは作れません")
        models["style"] = ("スタイル名だけ（比較用）",
                           {f: np.array([1.0 if style_of(f) == s else 0.0 for s in styles]) for f in pix})
    combos = [(m, k) for m in METHODS for k in models]
    label = lambda mk: f"{METHODS[mk[0]]}・{models[mk[1]][0]}"

    personas = make_personas(rng, genres, args.random_personas)
    print(f"ペルソナ {len(personas)} 人 × {args.reps} 回 = {len(personas) * args.reps} セッションを実行します")

    all_curves = {mk: [] for mk in combos}
    all_radar = {mk: [] for mk in combos}
    all_ideal, per_persona = [], []
    all_upper = {k: [] for k in models}
    i5 = server.N_TRAIN_TRIALS - 1
    for p in personas:
        util = true_utility(p, pix, rng)
        w_upper = {k: fit_upper_bound(util, feats) for k, (_, feats) in models.items()}
        curves = {mk: [] for mk in combos}
        upper = {k: [] for k in models}
        for _ in range(args.reps):
            out, ideal, evals = run_session(util, models, choose, rng, nprng)
            for mk in combos:
                curves[mk].append(out[mk][0])
                all_radar[mk].append(out[mk][1])
            all_ideal.append(ideal)
            for k, (_, feats) in models.items():
                upper[k].append(float(np.mean([server.predict(s, w_upper[k], feats) == ch for s, ch in evals])))
        for k in models:
            all_upper[k] += upper[k]
        mean5 = {mk: float(np.mean([c[i5] for c in curves[mk]])) for mk in combos}
        per_persona.append({"name": p["name"], "hit_rate_at_5": {f"{m}/{k}": v for (m, k), v in mean5.items()},
                            "curve": {f"{m}/{k}": [float(v) for v in np.mean(curves[(m, k)], axis=0)]
                                      for m, k in combos},
                            "upper": {k: float(np.mean(v)) for k, v in upper.items()}})
        print(f"  {p['name']:<12} 学習5問: " + "  ".join(
            f"{models[k][0][:4]} ランダム{mean5[('random', k)]:.0%}→適応的{mean5[('adaptive', k)]:.0%}"
            for k in models))
        for mk in combos:
            all_curves[mk] += curves[mk]

    summary = {
        "curve": {f"{m}/{k}": [float(v) for v in np.mean(all_curves[(m, k)], axis=0)] for m, k in combos},
        "radar_agreement": {f"{m}/{k}": float(np.mean(all_radar[(m, k)])) for m, k in combos},
        "ideal": float(np.mean(all_ideal)),
        "upper": {k: float(np.mean(v)) for k, v in all_upper.items()},
        # 適応的な質問選択 − ランダム の差(学習の質問数ごと)。ペルソナを単位とした95%信頼区間
        "diff_ci": {k: [paired_ci([r["curve"][f"adaptive/{k}"][j] - r["curve"][f"random/{k}"][j]
                                   for r in per_persona]) for j in range(N_TRAIN_MAX)] for k in models},
        "random": 1 / server.N_EVAL_CHOICES,
    }

    # ---- 保存(JSONとMarkdownの表) ----
    os.makedirs(OUT_DIR, exist_ok=True)
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M") + (f"_{args.tag}" if args.tag else "")
    meta = {"date": stamp, "reps": args.reps, "n_personas": len(personas), "temperature": args.temperature,
            "n_eval": N_EVAL, "seed": args.seed, "genres": genres,
            "same_genre_question": server.SAME_GENRE_QUESTION, "dataset_dir": os.getcwd()}
    with open(os.path.join(OUT_DIR, f"sim_{stamp}.json"), "w", encoding="utf-8") as f:
        json.dump({"meta": meta, "models": {k: v[0] for k, v in models.items()}, "methods": METHODS,
                   "summary": summary, "per_persona": per_persona, "personas": personas},
                  f, ensure_ascii=False, indent=2)

    cv = lambda m, k: summary["curve"][f"{m}/{k}"]
    lines = [f"# シミュレーション結果 {stamp}", "",
             f"- ペルソナ {len(personas)} 人 × {args.reps} 回、評価 {N_EVAL} 問（4枚から1枚）、"
             f"気まぐれさ {args.temperature}（0＝いつも一番好きな写真を選ぶ）",
             f"- ランダムに当てずっぽうで答えた場合 {summary['random']:.0%}",
             f"- 1つの質問の写真のジャンル：{'そろえる' if server.SAME_GENRE_QUESTION else '混ぜる'}", "",
             "## 学習の質問数と的中率（全ペルソナ平均）", "",
             "| 質問の出し方・モデル | " + " | ".join(f"{k}問" for k in range(1, N_TRAIN_MAX + 1)) + " |",
             "|---|" + "---|" * N_TRAIN_MAX]
    for m, k in combos:
        lines.append(f"| {label((m, k))} | " + " | ".join(f"{v:.0%}" for v in cv(m, k)) + " |")
    lines += ["", f"## 学習{server.N_TRAIN_TRIALS}問（アプリと同じ）での比較", "",
              "| モデル | ランダム | 適応的な質問選択 | 差 | レーダー一致度（ランダム→適応的な質問選択） |",
              "|---|---|---|---|---|"]
    for k in models:
        r, a = cv("random", k)[i5], cv("adaptive", k)[i5]
        ra, aa = summary["radar_agreement"][f"random/{k}"], summary["radar_agreement"][f"adaptive/{k}"]
        lines.append(f"| {models[k][0]} | {r:.0%} | {a:.0%} | {(a - r) * 100:+.0f}pt | {ra:.2f} → {aa:.2f} |")
    lines += ["", "## 情報が完全な場合の的中率の上限", "",
              "学習用写真全ての本当の好きさの順位で当てはめた場合（評価の質問は同じ）", "",
              "| モデル | 上限 |", "|---|---|"]
    lines += [f"| {models[k][0]} | {summary['upper'][k]:.0%} |" for k in models]
    lines += ["", "## 適応的な質問選択 − ランダム の差と95%信頼区間（ペルソナ単位）", "",
              "| モデル | " + " | ".join(f"{k}問" for k in range(1, N_TRAIN_MAX + 1)) + " |",
              "|---|" + "---|" * N_TRAIN_MAX]
    for k in models:
        lines.append(f"| {models[k][0]} | " + " | ".join(
            f"{m * 100:+.1f} [{lo * 100:+.1f}, {hi * 100:+.1f}]" for m, lo, hi in summary["diff_ci"][k]) + " |")
    lines += ["", f"## ペルソナ別（学習{server.N_TRAIN_TRIALS}問、ランダム → 適応的な質問選択）", "",
              "| ペルソナ | " + " | ".join(models[k][0] for k in models) + " |",
              "|---|" + "---|" * len(models)]
    for r in per_persona:
        h = r["hit_rate_at_5"]
        lines.append(f"| {r['name']} | " + " | ".join(
            f"{h[f'random/{k}']:.0%} → {h[f'adaptive/{k}']:.0%}" for k in models) + " |")
    md_path = os.path.join(OUT_DIR, f"sim_{stamp}.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"\n保存: {md_path}")


if __name__ == "__main__":
    main()
