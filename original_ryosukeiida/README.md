# 入力Token削減ツール

Sarashina APIで日本語プロンプトを二方式で圧縮し、独立した品質評価と機械的な保持チェックを行うWebアプリです。品質基準を満たさないときは元文を返します。

## 起動

Node.js 20以降を用意し、Sarashina APIコンソールでAPIキーを発行します。公式手順: https://docs.sarashina.ai/introduction

アプリのフォルダで `.env.local` を作り、キーを設定します。

```bash
cd "/Users/iidaryosuke/Downloads/B3/experiment/LLMexercise_team2/original_ryosukeiida"
touch .env.local
open -e .env.local
```

テキストエディットに次の1行を記入し、キー部分を実際の値に置き換えて保存します。

```text
SARASHINA_API_KEY=SarashinaのAPIキー
TARGET_OPENAI_API_KEY_LUNA=GPT-6 Luna用の大学提供APIキー
TARGET_OPENAI_API_KEY_SOL=GPT-6.1 Sol用の大学提供APIキー
TARGET_OPENAI_BASE_URL=大学指定の共通endpointのベースURL
# Optional: override assumed rates/fees (USD)
# GPT6_LUNA_INPUT_USD_PER_MILLION=0.10
# GPT6_1_SOL_INPUT_USD_PER_MILLION=2.00
# REDUCER_COST_USD_PER_RUN=0
# TOKEN_COUNT_COST_USD_PER_RUN=0
```

次にターミナルで実行します。

```bash
npm install
npm run dev
```

ブラウザで http://localhost:3000 を開きます。PythonサーバーとHugging Face tokenは使いません。GPTのtoken計数には、選択したモデル専用のAPIキーと、共通endpointのURLが必要です。`.env.local` はGitに登録しないでください。

## 品質保証

1. Sarashina 3.2 mini thinkingが、書き換え・要約案と重要度ベース抽出案を生成します。
2. 別リクエストで同じモデルが、目的・要件・固有名詞・数値・否定・例外・範囲・形式の保持を厳しく評価します。
3. URLとバッククォート内の文字列を保護記号で囲んで生成し、出力後に元の文字列へ復元します。数値や通常の語句は完全一致ではなく意味で評価します。
4. 品質5/5、評価器が報告した欠落なし、機械チェック通過の全条件を満たす候補だけ採用します。両案が通らない場合は元文をそのまま返します。両案が通った場合は文字数が短い候補を選びます。

この仕組みは品質を優先するため、削減率が0%になることがあります。LLMによる意味評価は絶対的な保証ではありません。重要な用途では採用された文章を人が確認してください。

## token数と費用比較

画面でGPT-6 LunaまたはGPT-6.1 Solを選ぶと、まず選択したendpointの `/responses/input_tokens` を試します。大学endpointがモデルをResponses API非対応として返した場合は、`/chat/completions` へ計測用リクエストを送り、応答の `usage.prompt_tokens` を使います。計測費は別表示し、実運用の差引節約額には含めません。差引額は「元文の入力費用 − 圧縮後の入力費用 − 圧縮費」です。

## 画像token比較（初期版）

スクリーンショットはPNGのまま縮小し、写真はJPEG品質も調整した3候補をブラウザ内で作ります。元画像と候補を選択中のGPT endpointで計測し、token数・入力費用・計測費を比較します。上のプロンプトが入力されている場合は画像と一緒に送って計測します。画像処理はブラウザ内で行い、計測時に元画像と候補を大学endpointへ送信します。対応形式はPNG/JPEG/WebP、元画像は5MB以下です。候補のプレビューを確認して、選択した画像をダウンロードできます。図表などの専用処理や自動の意味品質評価は未対応です。

費用比較はOpenAI標準の入力単価（Luna: $0.10 / 1M tokens、Sol: $2.00 / 1M tokens）による推定です。比較は高級LLMへの入力費用のみを対象とし、出力token料金や大学独自の単価・割引は含めません。Sarashinaサービスは現在無償ベータのため圧縮費用を $0 として計算します。ベータ終了後は圧縮費を設定に反映する必要があります。単価や実費は `.env.local` の `GPT6_LUNA_INPUT_USD_PER_MILLION`、`GPT6_1_SOL_INPUT_USD_PER_MILLION`、`REDUCER_COST_USD_PER_RUN`、`TOKEN_COUNT_COST_USD_PER_RUN` で上書きできます。
