# 写真の好み推定プロトタイプ

写真を選ぶだけで、その人の好みをAIが推定できるかを試すWebアプリです。
「学習ステップ(6枚から1枚 × 5回)」の選択だけで好みを推定し、
「評価ステップ(別の写真で4枚から1枚 × 8回)」の選択を何問当てられるか(的中率)で評価します。

## ブラウザで試す

**https://photo-preference-app.onrender.com**

インストールは不要です。URLを開いて「はじめる」を押すと始まります。

- しばらく使われていないと、最初の表示に1分ほどかかることがあります
- 回答と結果は保存されません

![説明画面](docs/screenshot.png)

## 使い方

1. ステップ1(学習): 6枚のうち、いちばん好きな写真を1枚クリック × 5回
2. ステップ2(評価): 別の写真4枚のうち、いちばん好きな写真を1枚クリック × 8回
   (1回の質問の写真はすべて同じジャンル。学習ステップの写真は、それまでの回答をもとに選ばれる(適応的な質問選択))
3. 結果画面
   - モデルごとの的中率(ランダムなら25%)
   - 学習の質問回数(1〜5回)と的中率のグラフ
   - 答え合わせ(各問のあなたの選択とAIの予想)
   - 推定した好みの傾向を10属性で表したレーダーチャート(的中率の計算には使わない)

## 仕組み

1. **写真の用意** (`fetch_unsplash.py`): Unsplashから4ジャンル(風景・街並み・室内・静物) × 見た目のスタイル5種類 × 5枚 = 100枚を取得
2. **前処理** (`precompute.py`): 全画像をCLIP(openai/clip-vit-base-patch32、CPU動作)で処理
   - CLIPの画像特徴(512次元)を主成分分析(PCA)で50次元に圧縮(先頭10/20/50個を各モデルで使う)
   - 比較用に、言葉で定義した10属性のスコアも計算
   - カテゴリごとに学習用60% / 評価用40% に分割(乱数シード固定)
3. **選好推定** (`server.py`): 選択確率 P(i) = exp(w・x_i) / Σ_j exp(w・x_j)
   (Plackett-Luceモデル)の対数尤度をL2正則化付きで最大化して重み w を推定。
   「10属性」「10次元」「20次元」「50次元」の4モデルを同じ選択データで推定して比較する
4. **画面** (`static/index.html`): 素のHTML+JavaScript。グラフはChart.js(CDN)

## 手元のPCで動かす(開発者向け)

ブラウザで試すだけなら、この手順は不要です。コードを変更したい場合や、回答を保存したい場合に使います。
Python 3.11 以上が必要です。以下はWindowsのPowerShellの例です。

```powershell
git clone https://github.com/OWU131323212/photo-preference-app.git
cd photo-preference-app
python -m venv venv
.\venv\Scripts\python.exe -m pip install -r requirements-server.txt
.\venv\Scripts\python.exe -m uvicorn server:app --port 8000
```

起動したら **http://localhost:8000** を開きます。写真と前処理済みのデータは含まれています。
回答と結果は `results/` に保存されます(環境変数 `SAVE_RESULTS=0` を付けて起動すると保存しません)。

### 前処理とシミュレーションを実行する場合

追加のパッケージをインストールします。前処理の初回実行時に、CLIPモデル(約600MB)が自動でダウンロードされます。

```powershell
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 写真を入れ替える場合

`images/` に写真を入れ(ファイル名は「01_ジャンル-スタイル_ID.jpg」)、前処理を再実行します。
Unsplashから取得し直す場合は、Access Keyが必要です(既存の写真は `images_old/` に退避されます)。

```powershell
$env:UNSPLASH_ACCESS_KEY = "取得したAccess Key"
python fetch_unsplash.py
python precompute.py
```

## ファイル構成

```
fetch_unsplash.py  # Unsplashから100枚取得 → images/, credits.json, photos.json(再現用ID一覧)
precompute.py      # 前処理: CLIP → 10属性スコア・PCA特徴・学習/評価の分割 → features.json
server.py          # FastAPIバックエンド(推定と評価)
simulate.py        # 評価者シミュレーション(仮想の被験者で何百回も試し、モデルを比較) → simulation/
gpt_evaluator.py   # GPTに写真を選ばせてモデルを比較(環境変数 OPENAI_API_KEY が必要、利用料がかかる) → simulation/
requirements-server.txt  # アプリの実行だけに必要なパッケージ
render.yaml        # Renderで公開するための設定
static/index.html  # フロントエンド(1ページ、ビルド不要)
images/            # 画像フォルダ
results/           # セッションごとの回答・結果(自動で作成)
```

## 評価者シミュレーション

好みのルールを決めた仮想の被験者(ペルソナ)に、アプリと同じ質問を何度も答えさせて
モデルの的中率を平均で比べます。好みは、モデルが使っていない情報
(画素から計算した明るさ・彩度・暖色度・ごちゃごちゃ度、写真のジャンル)で決めます。

```powershell
python simulate.py              # ペルソナごとに20回(数分かかる)
python simulate.py --reps 5     # 試しに少なく
```

結果は `simulation/sim_日時.md`(表)と `.json` に保存されます。

## 10属性の定義

| 属性 | 正例プロンプト | 負例プロンプト |
|---|---|---|
| 明るい | a bright photo | a dark photo |
| 暖色系 | a photo with warm colors | a photo with cold colors |
| 彩度が高い | a vivid colorful photo | a muted desaturated photo |
| 余白が多い | a minimal photo with lots of empty space | a busy cluttered photo |
| 自然 | a photo of nature | a photo of man-made objects |
| 人物 | a photo of people | a photo without people |
| 静かな雰囲気 | a calm quiet photo | an energetic dynamic photo |
| ノスタルジック | a nostalgic vintage photo | a modern contemporary photo |
| 都会的 | an urban city photo | a rural countryside photo |
| 接写 | a close-up photo | a wide landscape photo |

## 注意事項

- セッションデータはメモリ上に保持するため、サーバーを再起動すると消えます
- 1回のセッション中、同じ写真は二度出ません
- 評価ステップは8問なので、1回の結果は運の影響が大きいです
- `images/` の画像を入れ替えたら、必ず `python precompute.py` を再実行してください

## 写真について

`images/` の写真は [Unsplash](https://unsplash.com/) から取得したものです。撮影者と元の写真へのリンクは
`credits.json` にあります。写真の利用条件は [Unsplash License](https://unsplash.com/license) に従ってください。
