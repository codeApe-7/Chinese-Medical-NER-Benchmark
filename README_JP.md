# BiLSTM-CRF-BERT プロジェクト利用ガイド

**语言版本 / Language / 言語:** [中文](README.md) | [English](README_EN.md) | [日本語](README_JP.md)

## ✅ プロジェクト状態

すべてのモデルは正常に実装され、検証されました：
- ✅ BiLSTM ベースラインモデル（970K パラメータ）
- ✅ BiLSTM-CRF モデル（970K パラメータ）
- ✅ BiLSTM-CRF-BERT モデル（102M パラメータ）
- ✅ bert-base-chinese 事前学習済みモデルのダウンロード完了

## 📁 プロジェクト構造

```
LSTM_CRF/
├── config.py                   # 設定ファイル（BERT パラメータを含む）
├── train.py                    # 統合トレーニングスクリプト
├── test_models.py              # モデル検証スクリプト
├── validate_models.py          # 簡易検証スクリプト
├── download_bert.py            # BERT モデルダウンロードスクリプト
├── run_comparison.py           # 3モデル比較スクリプト
├── ner_predict.py              # 予測スクリプト
├── model/
│   ├── BiLSTM.py               # BiLSTM モデル
│   ├── BiLSTM_CRF.py           # BiLSTM-CRF モデル
│   └── BiLSTM_CRF_BERT.py      # BERT-CRF モデル
├── utils/
│   ├── common.py               # データ構築ユーティリティ
│   ├── data_lodaer.py          # 文字レベルデータローダー
│   └── bert_data_loader.py     # BERT データローダー
├── data/
│   ├── train.txt               # トレーニングデータ（2.2MB）
│   ├── vocab.txt               # 語彙（8KB）
│   └── tag2id.json             # ラベルマッピング
└── save_model/                 # モデル保存ディレクトリ
```

## 🚀 クイックスタート

### 1. 環境要件

```bash
Python 3.8+
torch >= 1.8.0
transformers >= 4.0.0
TorchCRF
scikit-learn
tqdm
```

### 2. 依存関係のインストール

```bash
pip install torch transformers TorchCRF scikit-learn tqdm
```

### 3. BERT モデルの検証

```bash
cd D:/AiProject/NLP-Knowledge-Graph/code/LSTM_CRF

# 方法1: Python で検証
python -c "from transformers import BertModel; BertModel.from_pretrained('bert-base-chinese'); print('BERT OK')"

# 方法2: 必要に応じて再ダウンロード
python download_bert.py
```

### 4. モデルのトレーニング

#### 単一モデルのトレーニング

`config.py` を編集し、26行目を修正：
```python
self.model = "BiLSTM"  # または "BiLSTM_CRF" または "BiLSTM_CRF_BERT"
```

次に実行：
```bash
python train.py
```

#### 3モデル比較トレーニング

```bash
python run_comparison.py
```

これにより、3つのモデルが順次トレーニングされ、比較レポートが `results/compare_report.md` に生成されます。

## ⚙️ 設定パラメータ

### 基本パラメータ (config.py)

```python
# モデル選択
self.model = "BiLSTM"  # "BiLSTM" | "BiLSTM_CRF" | "BiLSTM_CRF_BERT"

# トレーニングパラメータ
self.epochs = 20
self.batch_size = 16
self.dropout = 0.2

# LSTM パラメータ
self.embedding_dim = 300
self.hidden_dim = 256
self.LSTM_lr = 2e-3
self.CRF_lr = 1e-3

# BERT パラメータ
self.bert_model_name = 'bert-base-chinese'
self.bert_lr = 2e-5
self.freeze_bert = False
self.max_seq_length = 128
self.warmup_ratio = 0.1
self.weight_decay = 0.01
```

## 📊 モデル比較

| モデル | パラメータ数 | エンコーダー | デコーダー | 特徴 |
|--------|------------|------------|-----------|------|
| BiLSTM | 970K | BiLSTM | Softmax | ベースラインモデル |
| BiLSTM-CRF | 970K | BiLSTM | CRF | ラベル依存性を活用 |
| BiLSTM-CRF-BERT | 102M | BERT | CRF | 事前学習 + CRF |

## 📝 トレーニングプロセスの説明

### 1. BiLSTM モデル
- 文字埋め込み + BiLSTM エンコーディングを使用
- 各位置のラベルを Softmax で分類
- 損失関数：CrossEntropyLoss

### 2. BiLSTM-CRF モデル
- 文字埋め込み + BiLSTM エンコーディングを使用
- CRF レイヤーがラベル遷移確率をモデル化
- 損失関数：CRF 負の対数尤度

### 3. BiLSTM-CRF-BERT モデル
- BERT 事前学習済みモデルエンコーディングを使用
- サブワードアライメント問題を処理（最初のサブワードのみ参加）
- CRF レイヤーによるシーケンスデコーディング
- 階層的学習率：BERT (2e-5)、CRF (1e-3)

## 🎯 評価指標

トレーニング中に以下が出力されます：
- **Precision**（精度）：適合率
- **Recall**（再現率）：再現率
- **F1-Score**：F1 スコア
- **Training Loss**：トレーニング損失

最良のモデル（F1 に基づく）は自動的に `save_model/` ディレクトリに保存されます。

## 🔧 よくある質問

### Q1: BERT モデルのダウンロードに失敗する？

国内ミラーを使用：
```bash
export HF_ENDPOINT=https://hf-mirror.com
python download_bert.py
```

または ModelScope を使用：
```bash
pip install modelscope
from modelscope import snapshot_download
model_dir = snapshot_download('damo/nlp_bert_base-chinese')
```

### Q2: メモリ不足？

`config.py` を修正：
```python
self.batch_size = 8  # バッチサイズを減らす
self.freeze_bert = True  # BERT パラメータを凍結
```

### Q3: トレーニングが遅すぎる？

- エポック数を減らす
- GPU を使用（自動検出）
- BERT パラメータを凍結

### Q4: インポートエラー "No module named 'code.LSTM_CRF'"？

正しいディレクトリから実行してください：
```bash
cd D:/AiProject/NLP-Knowledge-Graph/code/LSTM_CRF
python train.py
```

## 📈 期待されるパフォーマンス

中国語医療 NER タスクに基づく：
- BiLSTM：F1 約 0.75-0.80
- BiLSTM-CRF：F1 約 0.80-0.85
- BiLSTM-CRF-BERT：F1 約 0.85-0.90+

## 🎓 技術的要点

### サブワードアライメント処理
BERT は WordPiece トークン化を使用し、1つの漢字が複数のサブワードに分割される可能性があります。処理戦略：
- 最初のサブワード位置のみがラベルを保持
- 他のサブワード位置は label=-100（損失関数で無視）
- label_mask が有効な位置をマーク

### CRF レイヤーの役割
- ラベルシーケンス依存関係をモデル化
- 不正なラベル遷移を防止（例：I-DIS → B-SYM）
- ビタビデコーディングで大域的最適経路を取得

### BERT の利点
- 事前学習済みの意味表現
- 双方向コンテキストエンコーディング
- 多義語と複雑な意味処理

## 📖 引用

このコードを使用する場合は、関連する論文を引用してください：
- BERT: Devlin et al., 2019
- CRF: Lafferty et al., 2001
- BiLSTM-CRF: Huang et al., 2015

## 📧 お問い合わせ

ご質問がある場合は、以下をご確認ください：
- GitHub Issues
- プロジェクトドキュメント
- コードコメント

---

**トレーニング頑張ってください！** 🎉
