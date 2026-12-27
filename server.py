# -*- coding: utf-8 -*-
"""
選好推定プロトタイプのバックエンド(FastAPI)。

流れ:
1. 学習ステップ: 学習用写真から6枚を提示 → 1枚選ぶ を N_TRAIN_TRIALS 回
   (QUESTION_METHOD="adaptive" なら、適応的な質問選択で毎回の6枚を選ぶ)
2. 評価ステップ: 評価用写真から4枚を提示 → 1枚選ぶ を N_EVAL_TRIALS 回
   (モデルは評価ステップの選択を一切学習に使わない)
   SAME_GENRE_QUESTION=True なら、1つの質問の写真はすべて同じジャンル
3. 結果: 学習ステップの選択だけで推定したモデルが、評価ステップの選択を
   何問当てられたか(的中率)を、モデルごと・学習の質問回数ごとに比較する

比較するモデル(すべて同じPlackett-Luceモデルで、使う特徴だけが違う):
- 10属性: 言葉で定義した10属性のスコア
- 10次元 / 20次元 / 50次元: CLIP埋め込みをPCAで圧縮した特徴

- POST /session/start : セッション開始
- GET  /trial         : 次の質問(提示する写真)を返す
- POST /choice        : 選択を記録
- GET  /result        : 的中率などの結果を返し、results/ に保存(SAVE_RESULTS=0 なら保存しない)
- /images/            : 画像の静的配信
- /                   : フロントエンド(static/index.html)の配信

起動方法: uvicorn server:app --port 8000
"""

import datetime
import json
import os
import uuid

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
from scipy.optimize import minimize

# ---- 前処理結果(features.json)の読み込み ----
with open("features.json", encoding="utf-8") as f:
    _data = json.load(f)

if "pca" not in _data:
    raise RuntimeError("features.json が古い形式です。python precompute.py を再実行してください")

ATTRIBUTES = _data["attributes"]                  # 10属性の名前リスト
ATTR_FEATURES = {k: np.array(v) for k, v in _data["features"].items()}  # ファイル名 → 10属性スコア
PCA_FEATURES = {k: np.array(v) for k, v in _data["pca"].items()}       # ファイル名 → PCA座標(最大50次元)
PCA_EXPLAINED = _data["pca_explained"]
SPLIT = _data["split"]
TRAIN_FILES = sorted(f for f, s in SPLIT.items() if s == "train")
EVAL_FILES = sorted(f for f, s in SPLIT.items() if s == "eval")
PCA_DIM = len(PCA_EXPLAINED)

# Unsplash写真の撮影者クレジット(fetch_unsplash.py が生成。無ければ空)
CREDITS = {}
if os.path.exists("credits.json"):
    with open("credits.json", encoding="utf-8") as f:
        CREDITS = json.load(f)

N_TRAIN_CHOICES = 6   # 学習ステップの提示枚数
N_EVAL_CHOICES = 4    # 評価ステップの提示枚数
SAME_GENRE_QUESTION = True  # 1つの質問の写真を同じジャンルでそろえる


def genre_of(f: str) -> str:
    """ファイル名「01_landscape-bright_xxxx.jpg」からジャンル名「landscape」を取り出す"""
    return f.split("_")[1].split("-")[0]


GENRES = sorted({genre_of(f) for f in SPLIT})


def max_questions(files: list[str], n: int) -> int:
    """写真を重複なく使って、n枚の質問を最大何問作れるか(ジャンルをそろえる場合はジャンルごとに数える)"""
    if not SAME_GENRE_QUESTION:
        return len(files) // n
    return sum(sum(genre_of(f) == g for f in files) // n for g in GENRES)


N_TRAIN_TRIALS = min(5, max_questions(TRAIN_FILES, N_TRAIN_CHOICES))   # 学習ステップの質問数
N_EVAL_TRIALS = min(10, max_questions(EVAL_FILES, N_EVAL_CHOICES))     # 評価ステップの質問数
L2_LAMBDA = 0.1       # L2正則化の強さ(データが少ないので重みが極端にならないよう抑える)
MAIN_MODEL = "pca50"  # 画面で「AIの予想」として代表して表示するモデル
# 学習ステップの質問の出し方: "adaptive"=適応的な質問選択(主モデルの推定をもとに選ぶ) / "random"=ランダム
QUESTION_METHOD = "adaptive"
QUESTION_METHOD_LABELS = {"adaptive": "適応的な質問選択", "random": "ランダム"}
RESULTS_DIR = "results"

# 比較するモデル: キー → (表示名, 画像ごとの特徴ベクトルを返す辞書)
MODELS = {"attr10": ("10属性（初期方式）", ATTR_FEATURES)}
for d in (10, 20, 50):
    if d <= PCA_DIM:
        MODELS[f"pca{d}"] = (f"{d}次元", {k: v[:d] for k, v in PCA_FEATURES.items()})
if MAIN_MODEL not in MODELS:
    MAIN_MODEL = list(MODELS)[-1]

if N_EVAL_TRIALS == 0:
    raise RuntimeError("評価用の写真が足りません。写真を増やして python precompute.py を再実行してください")

app = FastAPI(title="写真の好み推定プロトタイプ")

# 環境変数 SAVE_RESULTS=0 のとき、回答と結果をファイルに保存しない
SAVE_RESULTS = os.environ.get("SAVE_RESULTS", "1") != "0"
MAX_SESSIONS = 500  # メモリに残すセッション数の上限(超えたら古いものから消す)

# セッションデータ(メモリ上の辞書。DBは使わない)
sessions: dict[str, dict] = {}


# ---- Plackett-Luce(多項ロジット)モデルの推定 ----
def estimate_weights(trials: list[tuple[list[str], str]], feats: dict) -> np.ndarray:
    """
    選択データから重みベクトル w を推定する。
    選択確率 P(i) = exp(w・x_i) / Σ_j exp(w・x_j) の対数尤度を
    L2正則化付きで最大化する(= 負の対数尤度 + λ‖w‖² を最小化)。
    50次元でも速く解けるよう、勾配を与えてL-BFGS法で最適化する。
    """
    X_list = [np.stack([feats[f] for f in shown]) for shown, _ in trials]
    chosen_idx = [shown.index(chosen) for shown, chosen in trials]
    dim = X_list[0].shape[1]

    def loss_and_grad(w):
        loss = L2_LAMBDA * w @ w
        grad = 2 * L2_LAMBDA * w
        for X, ci in zip(X_list, chosen_idx):
            u = X @ w
            u = u - u.max()                  # オーバーフロー対策(softmaxの定石)
            p = np.exp(u) / np.exp(u).sum()  # 各画像が選ばれる確率
            loss -= np.log(p[ci])
            grad -= X[ci] - p @ X            # 選んだ画像の特徴 - 期待される特徴
        return loss, grad

    res = minimize(loss_and_grad, np.zeros(dim), jac=True, method="L-BFGS-B")
    return res.x


def _softmax(u: np.ndarray) -> np.ndarray:
    """最後の軸についてのsoftmax(効用 → 選ばれる確率)"""
    e = np.exp(u - u.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def posterior_samples(trials, feats: dict, rng: np.random.Generator, n_samples: int = 200):
    """
    「これまでの回答と矛盾しない好み w」の候補を n_samples 個取り出す(ラプラス近似)。
    推定値 w の周りに、推定のぶれ幅(ヘッセ行列の逆行列)に従って散らばる。
    回答が少ないうちは候補が大きく散らばり、回答が増えるほど推定値の近くに集まる。
    """
    dim = len(next(iter(feats.values())))
    w = estimate_weights(trials, feats) if trials else np.zeros(dim)
    H = 2 * L2_LAMBDA * np.eye(dim)
    for shown, _ in trials:
        X = np.stack([feats[f] for f in shown])
        p = _softmax(X @ w)
        m = p @ X
        H += X.T @ (p[:, None] * X) - np.outer(m, m)
    return w, rng.multivariate_normal(w, np.linalg.inv(H), size=n_samples)


def _mutual_info(U: np.ndarray) -> float:
    """
    提示する写真の組に対する「答えを聞いて得られる情報量」(相互情報量)。
    U: (候補の数, 写真の枚数) の効用。候補ごとに選ぶ写真がばらばらなほど大きい。
    = (全候補を混ぜた選択確率のエントロピー) - (候補ごとの選択確率のエントロピーの平均)
    """
    P = _softmax(U)
    ent = lambda p: -(p * np.log(p + 1e-12)).sum(axis=-1)
    return float(ent(P.mean(axis=0)) - ent(P).mean())


def select_adaptive(trials, pool: list[str], feats: dict, n: int, rng: np.random.Generator) -> list[str]:
    """
    適応的な質問選択: これまでの回答から好みの候補を作り、
    「候補ごとに選ぶ写真が分かれる」=答えを聞くと候補を一番絞り込める n 枚を選ぶ。
    全組み合わせは多すぎるので、1枚ずつ情報量が最も増える写真を足していく(貪欲法)。
    """
    _, W = posterior_samples(trials, feats, rng)
    X = np.stack([feats[f] for f in pool])
    U = W @ X.T                                   # (候補の数, 写真の数)
    chosen = [int(np.argmax(U.var(axis=0)))]      # 1枚目: 候補によって好きさが最もばらつく写真
    while len(chosen) < n:
        rest = [j for j in range(len(pool)) if j not in chosen]
        chosen.append(max(rest, key=lambda j: _mutual_info(U[:, chosen + [j]])))
    return [pool[j] for j in chosen]


def next_question(phase: str, index: int, used: set, train: list, genre_order: list[str],
                  method: str, feats: dict, rng: np.random.Generator) -> list[str]:
    """
    次の質問に出す写真を決める(アプリとシミュレーションの両方がこの関数を使う)。
    phase: "train"(学習) / "eval"(評価)、index: そのステップの何問目か(0始まり)
    used: 提示済みの写真、train: これまでの学習の回答、genre_order: ジャンルを出す順番
    method: "adaptive"(適応的な質問選択) / "random"、feats: 適応的な質問選択で使うモデルの特徴
    """
    pool, n = (TRAIN_FILES, N_TRAIN_CHOICES) if phase == "train" else (EVAL_FILES, N_EVAL_CHOICES)
    candidates = [f for f in pool if f not in used]
    if SAME_GENRE_QUESTION:
        # ジャンルを順番に回す(足りなければ次のジャンル)。質問の写真はすべてそのジャンルから選ぶ
        k = index % len(genre_order)
        for g in genre_order[k:] + genre_order[:k]:
            same = [f for f in candidates if genre_of(f) == g]
            if len(same) >= n:
                candidates = same
                break
    if phase == "train" and method == "adaptive":
        # 適応的な質問選択: これまでの回答から、答えを聞くと好みの候補を一番絞り込める写真を選ぶ
        shown = select_adaptive(train, candidates, feats, n, rng)
    else:
        shown = [str(f) for f in rng.choice(candidates, n, replace=False)]
    rng.shuffle(shown)  # 選んだ順が並び順に出ないよう混ぜる
    return shown


def predict(shown: list[str], w: np.ndarray, feats: dict) -> str:
    """提示された写真のうち、効用 w・x が最大のもの(=選ばれると予想される写真)を返す"""
    return max(shown, key=lambda f: float(feats[f] @ w))


def radar_profile(w: np.ndarray, feats: dict) -> list[float]:
    """
    レーダーチャート用に、推定した好みを10属性の言葉に翻訳する。
    全100枚について「モデルが予想する好きさ(w・x)」を計算し、それと各属性スコアとの
    相関係数(-1〜1)を求める。例えば「明るい」が+0.6なら、モデルが好きと予想する写真ほど明るい。
    (主モデルが10属性以外の特徴を使っていても、言葉で説明できるようにするため)
    """
    files = list(ATTR_FEATURES)
    u = np.array([float(feats[f] @ w) for f in files])
    A = np.stack([ATTR_FEATURES[f] for f in files])
    if u.std() < 1e-12:
        return [0.0] * len(ATTRIBUTES)
    return [round(float(np.corrcoef(u, A[:, k])[0, 1]), 4) for k in range(len(ATTRIBUTES))]


def image_info(f: str) -> dict:
    return {"filename": f, "url": f"/images/{f}", "credit": CREDITS.get(f)}


# ---- リクエストボディの定義 ----
class ChoiceRequest(BaseModel):
    session_id: str
    chosen: str   # 選ばれたファイル名


# ---- APIエンドポイント ----
@app.post("/session/start")
def start_session():
    """新しいセッションを開始して session_id を返す"""
    while len(sessions) >= MAX_SESSIONS:
        sessions.pop(next(iter(sessions)), None)
    session_id = str(uuid.uuid4())
    sessions[session_id] = {
        "train": [],     # [(提示した写真リスト, 選ばれた写真), ...]
        "eval": [],
        "current": None,
        "used": set(),   # 提示済みの写真(同じ写真を二度出さない)
        "rng": np.random.default_rng(),  # 写真選び・適応的な質問選択の「好みの候補」作りに使う乱数
        "started": datetime.datetime.now().isoformat(timespec="seconds"),
    }
    return {
        "session_id": session_id,
        "n_train_trials": N_TRAIN_TRIALS,
        "n_eval_trials": N_EVAL_TRIALS,
        "n_train_choices": N_TRAIN_CHOICES,
        "n_eval_choices": N_EVAL_CHOICES,
        "n_train_files": len(TRAIN_FILES),
        "n_eval_files": len(EVAL_FILES),
        "question_method": QUESTION_METHOD_LABELS[QUESTION_METHOD],
        "same_genre": SAME_GENRE_QUESTION,
    }


def get_session(session_id: str) -> dict:
    if session_id not in sessions:
        raise HTTPException(404, "セッションが見つかりません")
    return sessions[session_id]


@app.get("/trial")
def get_trial(session_id: str):
    """次の質問を返す。学習ステップ → 評価ステップ → 完了 の順に進む"""
    sess = get_session(session_id)
    if len(sess["train"]) < N_TRAIN_TRIALS:
        phase, index = "train", len(sess["train"])
    elif len(sess["eval"]) < N_EVAL_TRIALS:
        phase, index = "eval", len(sess["eval"])
    else:
        return {"phase": "done"}

    # 前回の質問に未回答ならそれを再提示(ページ再読み込み対策)
    if sess["current"] is None or sess["current"][0] != phase:
        if "genre_order" not in sess:
            sess["genre_order"] = [str(g) for g in sess["rng"].permutation(GENRES)]
        shown = next_question(phase, index, sess["used"], sess["train"], sess["genre_order"],
                              QUESTION_METHOD, MODELS[MAIN_MODEL][1], sess["rng"])
        sess["used"].update(shown)
        sess["current"] = (phase, shown)
    shown = sess["current"][1]
    return {"phase": phase, "index": index, "images": [image_info(f) for f in shown]}


@app.post("/choice")
def post_choice(req: ChoiceRequest):
    """現在の質問への回答を記録する"""
    sess = get_session(req.session_id)
    if sess["current"] is None:
        raise HTTPException(400, "回答待ちの質問がありません")
    phase, shown = sess["current"]
    if req.chosen not in shown:
        raise HTTPException(400, "選ばれた画像が提示リストに含まれていません")
    sess[phase].append((shown, req.chosen))
    sess["current"] = None
    return {"phase": phase, "n_train": len(sess["train"]), "n_eval": len(sess["eval"])}


@app.get("/result")
def get_result(session_id: str):
    """
    学習ステップの選択だけで各モデルを推定し、評価ステップの選択を何問当てたかを返す。
    学習の質問回数を1回〜全回と増やしたときの的中率の変化(curve)も計算する。
    """
    sess = get_session(session_id)
    train, evals = sess["train"], sess["eval"]
    if len(train) < N_TRAIN_TRIALS or len(evals) < N_EVAL_TRIALS:
        raise HTTPException(400, "まだすべての質問に回答していません")

    curve = {}      # モデル → [学習1回での的中率, 2回での的中率, ...]
    final_w = {}    # モデル → 全学習データで推定した重み
    for key, (_, feats) in MODELS.items():
        curve[key] = []
        for k in range(1, len(train) + 1):
            w = estimate_weights(train[:k], feats)
            hits = sum(predict(shown, w, feats) == chosen for shown, chosen in evals)
            curve[key].append(hits / len(evals))
        final_w[key] = w

    questions = []
    for shown, chosen in evals:
        preds = {key: predict(shown, final_w[key], feats) for key, (_, feats) in MODELS.items()}
        questions.append({
            "images": [image_info(f) for f in shown],
            "chosen": chosen,
            "predictions": preds,
        })

    result = {
        "models": [{"key": k, "label": label} for k, (label, _) in MODELS.items()],
        "main_model": MAIN_MODEL,
        "saved": SAVE_RESULTS,
        "question_method": QUESTION_METHOD_LABELS[QUESTION_METHOD],
        "hit_rate": {k: c[-1] for k, c in curve.items()},
        "hits": {k: round(c[-1] * len(evals)) for k, c in curve.items()},
        "curve": curve,
        "n_eval": len(evals),
        "random_rate": 1 / N_EVAL_CHOICES,
        "n_eval_choices": N_EVAL_CHOICES,
        "questions": questions,
        "attributes": ATTRIBUTES,
        "radar": radar_profile(final_w[MAIN_MODEL], MODELS[MAIN_MODEL][1]),
        "pca_kept": {k: round(sum(PCA_EXPLAINED[:int(k[3:])]), 4) for k in MODELS if k.startswith("pca")},
    }

    # 回答と結果をファイルに保存
    if SAVE_RESULTS:
        os.makedirs(RESULTS_DIR, exist_ok=True)
        stamp = sess["started"].replace(":", "").replace("-", "")
        with open(os.path.join(RESULTS_DIR, f"session_{stamp}_{session_id[:8]}.json"), "w", encoding="utf-8") as f:
            json.dump({
                "session_id": session_id,
                "started": sess["started"],
                "question_method": QUESTION_METHOD,
                "question_model": MAIN_MODEL,
                "same_genre": SAME_GENRE_QUESTION,
                "train": [{"shown": s, "chosen": c} for s, c in train],
                "eval": [{"shown": s, "chosen": c} for s, c in evals],
                "hit_rate": result["hit_rate"],
                "curve": curve,
            }, f, ensure_ascii=False, indent=2)

    return result


# ---- 静的ファイル配信 ----
@app.get("/")
def index():
    """フロントエンドのHTMLを返す"""
    return FileResponse("static/index.html")


app.mount("/images", StaticFiles(directory="images"), name="images")
app.mount("/static", StaticFiles(directory="static"), name="static")
