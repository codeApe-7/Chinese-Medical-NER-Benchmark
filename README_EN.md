# BiLSTM-CRF-BERT Project User Guide

**语言版本 / Language / 言語:** [中文](README.md) | [English](README_EN.md) | [日本語](README_JP.md)

## ✅ Project Status

All models have been successfully implemented and verified:
- ✅ BiLSTM Baseline Model (970K parameters)
- ✅ BiLSTM-CRF Model (970K parameters)
- ✅ BiLSTM-CRF-BERT Model (102M parameters)
- ✅ bert-base-chinese Pre-trained Model Downloaded

## 📁 Project Structure

```
LSTM_CRF/
├── config.py                   # Configuration file (including BERT parameters)
├── train.py                    # Unified training script
├── test_models.py              # Model validation script
├── validate_models.py          # Simplified validation script
├── download_bert.py            # BERT model download script
├── run_comparison.py           # Three-model comparison script
├── ner_predict.py              # Prediction script
├── model/
│   ├── BiLSTM.py               # BiLSTM model
│   ├── BiLSTM_CRF.py           # BiLSTM-CRF model
│   └── BiLSTM_CRF_BERT.py      # BERT-CRF model
├── utils/
│   ├── common.py               # Data construction utilities
│   ├── data_lodaer.py          # Character-level data loader
│   └── bert_data_loader.py     # BERT data loader
├── data/
│   ├── train.txt               # Training data (2.2MB)
│   ├── vocab.txt               # Vocabulary (8KB)
│   └── tag2id.json             # Label mapping
└── save_model/                 # Model save directory
```

## 🚀 Quick Start

### 1. Environment Requirements

```bash
Python 3.8+
torch >= 1.8.0
transformers >= 4.0.0
TorchCRF
scikit-learn
tqdm
```

### 2. Install Dependencies

```bash
pip install torch transformers TorchCRF scikit-learn tqdm
```

### 3. Verify BERT Model

```bash
cd D:/AiProject/NLP-Knowledge-Graph/code/LSTM_CRF

# Method 1: Verify using Python
python -c "from transformers import BertModel; BertModel.from_pretrained('bert-base-chinese'); print('BERT OK')"

# Method 2: Re-download if needed
python download_bert.py
```

### 4. Train Models

#### Train a Single Model

Edit `config.py`, modify line 26:
```python
self.model = "BiLSTM"  # or "BiLSTM_CRF" or "BiLSTM_CRF_BERT"
```

Then run:
```bash
python train.py
```

#### Three-Model Comparison Training

```bash
python run_comparison.py
```

This will sequentially train all three models and generate a comparison report to `results/compare_report.md`.

## ⚙️ Configuration Parameters

### Basic Parameters (config.py)

```python
# Model Selection
self.model = "BiLSTM"  # "BiLSTM" | "BiLSTM_CRF" | "BiLSTM_CRF_BERT"

# Training Parameters
self.epochs = 20
self.batch_size = 16
self.dropout = 0.2

# LSTM Parameters
self.embedding_dim = 300
self.hidden_dim = 256
self.LSTM_lr = 2e-3
self.CRF_lr = 1e-3

# BERT Parameters
self.bert_model_name = 'bert-base-chinese'
self.bert_lr = 2e-5
self.freeze_bert = False
self.max_seq_length = 128
self.warmup_ratio = 0.1
self.weight_decay = 0.01
```

## 📊 Model Comparison

| Model | Parameters | Encoder | Decoder | Features |
|-------|-----------|---------|---------|----------|
| BiLSTM | 970K | BiLSTM | Softmax | Baseline model |
| BiLSTM-CRF | 970K | BiLSTM | CRF | Leverages label dependencies |
| BiLSTM-CRF-BERT | 102M | BERT | CRF | Pre-training + CRF |

## 📝 Training Process Description

### 1. BiLSTM Model
- Uses character embedding + BiLSTM encoding
- Softmax classification for each position label
- Loss function: CrossEntropyLoss

### 2. BiLSTM-CRF Model
- Uses character embedding + BiLSTM encoding
- CRF layer models label transition probabilities
- Loss function: CRF negative log-likelihood

### 3. BiLSTM-CRF-BERT Model
- Uses BERT pre-trained model encoding
- Handles subword alignment (only first subword participates)
- CRF layer for sequence decoding
- Layered learning rates: BERT (2e-5), CRF (1e-3)

## 🎯 Evaluation Metrics

Training outputs include:
- **Precision**: Precision rate
- **Recall**: Recall rate
- **F1-Score**: F1 score
- **Training Loss**: Training loss

The best model (based on F1) is automatically saved to the `save_model/` directory.

## 🔧 Common Issues

### Q1: BERT Model Download Failed?

Use domestic mirror:
```bash
export HF_ENDPOINT=https://hf-mirror.com
python download_bert.py
```

Or use ModelScope:
```bash
pip install modelscope
from modelscope import snapshot_download
model_dir = snapshot_download('damo/nlp_bert_base-chinese')
```

### Q2: Out of Memory?

Modify `config.py`:
```python
self.batch_size = 8  # Reduce batch size
self.freeze_bert = True  # Freeze BERT parameters
```

### Q3: Training Too Slow?

- Reduce epochs
- Use GPU (auto-detected)
- Freeze BERT parameters

### Q4: Import Error "No module named 'code.LSTM_CRF'"?

Make sure to run from the correct directory:
```bash
cd D:/AiProject/NLP-Knowledge-Graph/code/LSTM_CRF
python train.py
```

## 📈 Expected Performance

Based on Chinese medical NER tasks:
- BiLSTM: F1 approximately 0.75-0.80
- BiLSTM-CRF: F1 approximately 0.80-0.85
- BiLSTM-CRF-BERT: F1 approximately 0.85-0.90+

## 🎓 Technical Highlights

### Subword Alignment Handling
BERT uses WordPiece tokenization, where a Chinese character may be split into multiple subwords. Our processing strategy:
- Only the first subword position retains the label
- Other subword positions have label=-100 (ignored by loss function)
- label_mask marks valid positions

### CRF Layer Function
- Models label sequence dependencies
- Prevents illegal label transitions (e.g., I-DIS → B-SYM)
- Viterbi decoding for globally optimal path

### BERT Advantages
- Pre-trained semantic representations
- Bidirectional context encoding
- Handles polysemy and complex semantics

## 📖 Citations

If using this code, please cite the relevant papers:
- BERT: Devlin et al., 2019
- CRF: Lafferty et al., 2001
- BiLSTM-CRF: Huang et al., 2015

## 📧 Contact

For questions, please check:
- GitHub Issues
- Project documentation
- Code comments

---

**Happy Training!** 🎉
