# 入力Token削減ツール

日本語プロンプトを二つの方法で圧縮し、候補の品質・トークン数を比較するローカルWebアプリです。モデル推論はMac上で行い、外部API料金は発生しません。

## 必要なもの

- Node.js 20以降
- Python 3.10以降
- Hugging FaceアカウントとUser Access Token（モデルへのアクセス許可）
- Meta Llama 3.2 Community Licenseへの同意（モデルページで求められる場合）

## 初回セットアップ

ターミナルを2つ開き、どちらも `original_ryosukeiida` フォルダに移動します。

### 1. Python推論サーバー

```bash
cd local_llama
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

`.env` の `HF_TOKEN` にHugging Face User Access Tokenを設定します。トークンはチャットやソースコードに貼らず、読み取り権限を最小限にしてください。モデルの利用規約への同意が必要な場合は、Hugging Faceのモデルページで先に同意します。

```bash
set -a
source .env
set +a
uvicorn server:app --host 127.0.0.1 --port 8000
```

初回は約1Bパラメータのモデルをダウンロードします。時間とディスク容量が必要です。Apple SiliconではMPSを利用し、その他のMacではCPU実行になる場合があります。

### 2. Web画面

別ターミナルで:

```bash
cd "/Users/iidaryosuke/Downloads/B3/experiment/LLMexercise_team2/original_ryosukeiida"
npm install
npm run dev
```

ブラウザで http://localhost:3000 を開きます。利用時はPythonサーバーとNext.jsの両方を起動しておきます。

## 仕組みと制約

Llama 3.2 1Bを一度の生成で二つの候補と品質評価を含むJSONとして生成します。採用は品質4以上の候補中でトークン数が少ないもの、両方4未満なら品質点が高いものです。トークン数は同じHugging Face tokenizerで計測します。1Bモデルの日本語品質は大規模モデルより低い可能性があり、品質スコアも自動評価なので候補を確認してください。

Hugging Face tokenはモデルの取得・アクセス認証に使います。推論処理はローカルです。モデルの初回ダウンロード時にはHugging Faceへ接続します。tokenは`.env`で管理し、Gitに登録しないでください。
