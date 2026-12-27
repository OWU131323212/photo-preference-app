# -*- coding: utf-8 -*-
"""
GPT評価者: GPTに「好みの説明(ペルソナ)」を与え、アプリと同じ質問
(学習: 6枚から1枚、評価: 4枚から1枚)に実際の写真を見て答えさせ、各モデルの的中率を比べる。

simulate.py(アルゴリズムの仮想被験者)との違い:
- 好みのルールを数式で決めず、GPTが写真を見て選ぶ → より人間に近い「言葉にしにくい好み」で答える
- 本当の好みが数値で分からないので、レーダーチャートの正しさは測れない
  代わりに「同じ評価の質問を、写真の並び順を変えてもう一度聞く」ことで、GPTの答えのぶれ(一貫性)を測る。
  一貫性は、どんなモデルでも超えにくい的中率の上限の目安になる(simulate.py の「理想」にあたる)
- 質問の作り方・推定・予想は simulate.py と同じく server.py の関数を使う(アプリと同じアルゴリズム)

答えは gpt_cache/answers.jsonl に保存し、同じ質問(同じモデル・ペルソナ・同じ写真の並び)は二度聞かない。
→ 同じ --seed で再実行すると、APIを呼ばずに同じ結果が出る(再現できる・費用がかからない)

実行方法:
  python gpt_evaluator.py --dry-run                 (APIを呼ばずに、呼び出し回数の見込みだけ表示)
  python gpt_evaluator.py --reps 1 --personas 2     (少しだけ試す)
  python gpt_evaluator.py --model gpt-4o-mini --reps 3     (モデルを指定する。既定は gpt-6.2-sol)
結果は simulation/gpt_日時.md と .json に保存する。
"""

import argparse
import base64
import datetime
import hashlib
import io
import json
import os
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from dotenv import load_dotenv
from PIL import Image

import server  # 推定モデル・写真の分割・特徴・質問選びはアプリと同じものを使う

OUT_DIR = "simulation"
CACHE_PATH = os.path.join("gpt_cache", "answers.jsonl")
IMAGE_SIZE = 512  # GPTに送る写真の長い辺(px)。小さいほど安い

N_TRAIN = server.N_TRAIN_TRIALS  # 学習の質問数(アプリと同じ5問)
N_EVAL = server.N_EVAL_TRIALS    # 評価の質問数(アプリと同じ8問)
METHODS = {"random": "ランダム", "adaptive": "適応的な質問選択"}

# ---- ペルソナ(GPTに与える好みの説明) ----
# 「なし」はGPT自身の好みで選ばせる。
PERSONAS = [
    {"name": "指定なし（GPT自身の好み）", "text": ""},
    {"name": "爽やか好き", "text": "朝の光のような、軽やかで爽やかな雰囲気の写真が好き。重苦しい写真は苦手。"},
    {"name": "落ち着き・陰影好き", "text": "光と影のコントラストがあり、静かで落ち着いた、少しドラマチックな写真が好き。"},
    {"name": "余白好き", "text": "物が少なく余白が多い、すっきり整った写真が好き。ごちゃごちゃした写真は苦手。"},
    {"name": "やわらかい色好き", "text": "淡くてやさしい色合いの、ふんわりした写真が好き。強い色は苦手。"},
    {"name": "にぎやか好き", "text": "色がはっきりしていて元気な、にぎやかで楽しい雰囲気の写真が好き。地味な写真は退屈に感じる。"},
    {"name": "温かみ好き", "text": "夕方の光のような、温かくてぬくもりを感じる色の写真が好き。冷たい印象の写真は苦手。"},
]

SYSTEM_PROMPT = (
    "あなたは写真の好みを調べる実験の参加者です。毎回、同じジャンルの写真が何枚か番号付きで示されます。"
    "あなたの好みで、一番好きな写真を1枚だけ選んでください。正解はありません。"
    "答えは JSON で {\"choice\": 番号, \"reason\": \"選んだ理由(30字以内)\"} の形だけを返してください。"
)


def persona_prompt(p: dict) -> str:
    if not p["text"]:
        return "あなた自身の感覚で、一番好きだと思う写真を選んでください。"
    return f"あなたの好み: {p['text']}\nこの好みの人になりきって、一番好きな写真を選んでください。"


# ---- 写真をGPTに送れる形にする(縮小してbase64、結果はメモリに保持) ----
_img_cache: dict[str, str] = {}


def image_data_url(f: str) -> str:
    if f not in _img_cache:
        im = Image.open(os.path.join("images", f)).convert("RGB")
        im.thumbnail((IMAGE_SIZE, IMAGE_SIZE))
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=85)
        _img_cache[f] = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()
    return _img_cache[f]


# ---- GPTへの質問(答えはファイルに保存して再利用) ----
class GPTEvaluator:
    def __init__(self, model: str, temperature, max_calls: int, dry_run: bool):
        self.model, self.temperature, self.max_calls, self.dry_run = model, temperature, max_calls, dry_run
        self.lock = threading.Lock()
        self.calls = 0           # 今回の実行で実際にAPIを呼んだ回数
        self.cache_hits = 0
        self.tokens = {"input": 0, "output": 0}
        self.failures = 0        # 答えを読み取れず、ランダムで代用した回数
        self.cache = {}
        if os.path.exists(CACHE_PATH):
            with open(CACHE_PATH, encoding="utf-8") as fp:
                for line in fp:
                    r = json.loads(line)
                    self.cache[r["key"]] = r
        self.client = None
        if not dry_run:
            load_dotenv()
            if not os.environ.get("OPENAI_API_KEY"):
                raise SystemExit("環境変数 OPENAI_API_KEY を設定してください")
            from openai import OpenAI
            self.client = OpenAI()

    def _key(self, persona: dict, shown: list[str]) -> str:
        raw = json.dumps([self.model, self.temperature, SYSTEM_PROMPT, persona["text"], shown], ensure_ascii=False)
        return hashlib.sha256(raw.encode()).hexdigest()[:24]

    def choose(self, persona: dict, shown: list[str], rng: random.Random) -> str:
        key = self._key(persona, shown)
        with self.lock:
            if key in self.cache:
                self.cache_hits += 1
                return self.cache[key]["chosen"]
            if self.dry_run:  # 回数の見込みだけ数える(答えはランダム)
                self.calls += 1
                return rng.choice(shown)
            if self.calls >= self.max_calls:
                raise SystemExit(f"API呼び出しが上限 {self.max_calls} 回に達したので止めました(--max-calls で変更)")
            self.calls += 1

        content = [{"type": "text", "text": persona_prompt(persona) + f"\n写真は{len(shown)}枚です。"}]
        for i, f in enumerate(shown, 1):
            content.append({"type": "text", "text": f"写真{i}"})
            content.append({"type": "image_url", "image_url": {"url": image_data_url(f), "detail": "low"}})
        kwargs = {}
        if self.temperature is not None:
            kwargs["temperature"] = self.temperature

        choice, reason, raw = None, "", ""
        for attempt in range(3):
            try:
                res = self.client.chat.completions.create(
                    model=self.model,
                    messages=[{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": content}],
                    response_format={"type": "json_object"},
                    **kwargs,
                )
                raw = res.choices[0].message.content or ""
                if res.usage:
                    with self.lock:
                        self.tokens["input"] += res.usage.prompt_tokens
                        self.tokens["output"] += res.usage.completion_tokens
                data = json.loads(raw)
                c = int(data["choice"])
                if 1 <= c <= len(shown):
                    choice, reason = c, str(data.get("reason", ""))
                    break
            except Exception as e:  # 通信エラー・形式の誤りは少し待って聞き直す
                raw = f"{type(e).__name__}: {e}"
                time.sleep(2 * (attempt + 1))

        if choice is None:  # 3回とも失敗: ランダムで代用し、保存はしない(次回聞き直す)
            with self.lock:
                self.failures += 1
            print(f"  ! 答えを読み取れませんでした({raw[:80]})。ランダムで代用")
            return rng.choice(shown)

        chosen = shown[choice - 1]
        rec = {"key": key, "model": self.model, "persona": persona["name"], "shown": shown,
               "choice": choice, "chosen": chosen, "reason": reason}
        with self.lock:
            self.cache[key] = rec
            os.makedirs(os.path.dirname(CACHE_PATH), exist_ok=True)
            with open(CACHE_PATH, "a", encoding="utf-8") as fp:
                fp.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return chosen


# ---- 1セッション(simulate.run_session と同じ流れ。答えるのがGPTになる) ----
def run_session(persona, evaluator: GPTEvaluator, models, methods, seed):
    rng = random.Random(seed)
    nprng = np.random.default_rng(seed)
    ask = lambda shown: evaluator.choose(persona, shown, rng)

    genre_order = [str(g) for g in nprng.permutation(server.GENRES)]
    used_eval, evals = set(), []
    for i in range(N_EVAL):
        shown = server.next_question("eval", i, used_eval, [], genre_order, "random", None, nprng)
        used_eval.update(shown)
        evals.append((shown, ask(shown)))

    # 一貫性: 評価の質問を、写真の並びを逆にしてもう一度聞き、同じ写真を選ぶか
    consistency = float(np.mean([ask(list(reversed(s))) == ch for s, ch in evals]))

    used_rand, random_questions = set(), []
    for i in range(N_TRAIN):
        shown = server.next_question("train", i, used_rand, [], genre_order, "random", None, nprng)
        used_rand.update(shown)
        random_questions.append(shown)
    random_answers = []  # ランダムな学習の質問は全モデル共通なので、答えも1回だけ聞く

    out = {}
    for method in methods:
        for key, (_, feats) in models.items():
            train, curve, used = [], [], set()
            for k in range(N_TRAIN):
                if method == "random":
                    shown = random_questions[k]
                    if len(random_answers) <= k:
                        random_answers.append(ask(shown))
                    chosen = random_answers[k]
                else:  # 適応的な質問選択: このモデルのこれまでの推定をもとに選ぶ
                    shown = server.next_question("train", k, used, train, genre_order, "adaptive", feats, nprng)
                    used.update(shown)
                    chosen = ask(shown)
                train.append((shown, chosen))
                w = server.estimate_weights(train, feats)
                curve.append(float(np.mean([server.predict(s, w, feats) == ch for s, ch in evals])))
            out[f"{method}/{key}"] = curve
    return out, consistency


def main():
    ap = argparse.ArgumentParser(description="GPTを評価者にして、各モデルの的中率を比べる")
    ap.add_argument("--model", default="gpt-6.2-sol", help="使うGPTのモデル名")
    ap.add_argument("--reps", type=int, default=3, help="ペルソナごとの繰り返し回数")
    ap.add_argument("--personas", type=int, default=len(PERSONAS), help="使うペルソナの人数(先頭から)")
    ap.add_argument("--methods", default="random,adaptive", help="学習の質問の出し方(random,adaptive)")
    ap.add_argument("--models", default=",".join(server.MODELS), help="比べるモデル(例: attr10,pca50)")
    ap.add_argument("--temperature", type=float, default=None,
                    help="GPTの答えのばらつき。省略時はモデルの既定値(対応しないモデルもある)")
    ap.add_argument("--workers", type=int, default=4, help="同時に進めるセッション数")
    ap.add_argument("--max-calls", type=int, default=2000, help="API呼び出しの上限(費用の安全装置)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dry-run", action="store_true", help="APIを呼ばずに呼び出し回数の見込みだけ出す")
    args = ap.parse_args()

    methods = [m for m in args.methods.split(",") if m in METHODS]
    models = {k: server.MODELS[k] for k in args.models.split(",") if k in server.MODELS}
    personas = PERSONAS[:args.personas]
    evaluator = GPTEvaluator(args.model, args.temperature, args.max_calls, args.dry_run)

    jobs = [(p, r) for p in personas for r in range(args.reps)]
    print(f"モデル {args.model}: ペルソナ {len(personas)} 人 × {args.reps} 回 = {len(jobs)} セッション"
          f"{'（試算のみ）' if args.dry_run else ''}")
    start = time.time()

    def job(pr):
        p, r = pr
        out, cons = run_session(p, evaluator, models, methods, seed=args.seed * 1000 + r)
        print(f"  {p['name']} {r + 1}回目: 一貫性 {cons:.0%}  " + "  ".join(
            f"{k}={v[-1]:.0%}" for k, v in out.items()))
        return p["name"], out, cons

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        results = list(ex.map(job, jobs))
    elapsed = time.time() - start

    print(f"\nAPI呼び出し {evaluator.calls} 回（保存済みの答えを再利用 {evaluator.cache_hits} 回）、"
          f"トークン 入力 {evaluator.tokens['input']:,} / 出力 {evaluator.tokens['output']:,}、{elapsed:.0f}秒")
    if args.dry_run:
        print("試算のみのため、結果は保存しません")
        return

    combos = [f"{m}/{k}" for m in methods for k in models]
    curve = {c: [float(v) for v in np.mean([o[c] for _, o, _ in results], axis=0)] for c in combos}
    consistency = float(np.mean([c for _, _, c in results]))
    per_persona = {}
    for p in personas:
        rs = [(o, c) for n, o, c in results if n == p["name"]]
        per_persona[p["name"]] = {"consistency": float(np.mean([c for _, c in rs])),
                                  **{c: float(np.mean([o[c][-1] for o, _ in rs])) for c in combos}}

    os.makedirs(OUT_DIR, exist_ok=True)
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M")
    meta = {"date": stamp, "gpt_model": args.model, "temperature": args.temperature, "reps": args.reps,
            "personas": [p["name"] for p in personas], "n_train": N_TRAIN, "n_eval": N_EVAL, "seed": args.seed,
            "api_calls": evaluator.calls, "cache_hits": evaluator.cache_hits, "tokens": evaluator.tokens,
            "failures": evaluator.failures, "seconds": round(elapsed)}
    with open(os.path.join(OUT_DIR, f"gpt_{stamp}.json"), "w", encoding="utf-8") as f:
        json.dump({"meta": meta, "models": {k: v[0] for k, v in models.items()}, "curve": curve,
                   "consistency": consistency, "per_persona": per_persona, "persona_texts": personas},
                  f, ensure_ascii=False, indent=2)

    name = lambda c: f"{METHODS[c.split('/')[0]]}・{models[c.split('/')[1]][0]}"
    lines = [f"# GPT評価者の結果 {stamp}", "",
             f"- GPTモデル `{args.model}`、ペルソナ {len(personas)} 人 × {args.reps} 回、"
             f"学習 {N_TRAIN} 問（6枚から1枚）、評価 {N_EVAL} 問（4枚から1枚）",
             f"- ランダムに当てずっぽうで答えた場合 {1 / server.N_EVAL_CHOICES:.0%}",
             f"- **GPTの一貫性 {consistency:.0%}**（評価の質問を並び順を変えて聞き直し、同じ写真を選んだ割合。的中率の上限の目安）",
             f"- API呼び出し {evaluator.calls} 回（再利用 {evaluator.cache_hits} 回）、"
             f"入力 {evaluator.tokens['input']:,} / 出力 {evaluator.tokens['output']:,} トークン、"
             f"読み取り失敗 {evaluator.failures} 回", "",
             "## 学習の質問数と的中率（全ペルソナ平均）", "",
             "| 質問の出し方・モデル | " + " | ".join(f"{k}問" for k in range(1, N_TRAIN + 1)) + " |",
             "|---|" + "---|" * N_TRAIN]
    for c in combos:
        lines.append(f"| {name(c)} | " + " | ".join(f"{v:.0%}" for v in curve[c]) + " |")
    lines += ["", f"## ペルソナ別（学習{N_TRAIN}問）", "",
              "| ペルソナ | 一貫性 | " + " | ".join(name(c) for c in combos) + " |",
              "|---|---|" + "---|" * len(combos)]
    for n, r in per_persona.items():
        lines.append(f"| {n} | {r['consistency']:.0%} | " + " | ".join(f"{r[c]:.0%}" for c in combos) + " |")
    md_path = os.path.join(OUT_DIR, f"gpt_{stamp}.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"保存: {md_path}")


if __name__ == "__main__":
    main()
