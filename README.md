# BiLSTM-CRF-BERT 项目使用指南

**语言版本 / Language / 言語:** [中文](README.md) | [English](README_EN.md) | [日本語](README_JP.md)

## ✅ 项目状态

所有模型已成功实现并验证通过：
- ✅ BiLSTM 基线模型 (970K 参数)
- ✅ BiLSTM-CRF 模型 (970K 参数)
- ✅ BiLSTM-CRF-BERT 模型 (102M 参数)
- ✅ bert-base-chinese 预训练模型已下载

## 📁 项目结构

```
LSTM_CRF/
├── config.py                   # 配置文件（含BERT参数）
├── train.py                    # 统一训练脚本
├── test_models.py              # 模型验证脚本
├── validate_models.py          # 简化验证脚本
├── download_bert.py            # BERT模型下载脚本
├── run_comparison.py           # 三模型对比脚本
├── ner_predict.py              # 预测脚本
├── model/
│   ├── BiLSTM.py               # BiLSTM模型
│   ├── BiLSTM_CRF.py           # BiLSTM-CRF模型
│   └── BiLSTM_CRF_BERT.py      # BERT-CRF模型
├── utils/
│   ├── common.py               # 数据构建工具
│   ├── data_lodaer.py          # 字符级数据加载器
│   └── bert_data_loader.py     # BERT数据加载器
├── data/
│   ├── train.txt               # 训练数据 (2.2MB)
│   ├── vocab.txt               # 词表 (8KB)
│   └── tag2id.json             # 标签映射
└── save_model/                 # 模型保存目录
```

## 🚀 快速开始

### 1. 环境要求

```bash
Python 3.8+
torch >= 1.8.0
transformers >= 4.0.0
TorchCRF
scikit-learn
tqdm
```

### 2. 安装依赖

```bash
pip install torch transformers TorchCRF scikit-learn tqdm
```

### 3. 验证BERT模型

```bash
cd D:/AiProject/NLP-Knowledge-Graph/code/LSTM_CRF

# 方法1: 使用Python验证
python -c "from transformers import BertModel; BertModel.from_pretrained('bert-base-chinese'); print('BERT OK')"

# 方法2: 如果需要重新下载
python download_bert.py
```

### 4. 训练模型

#### 训练单个模型

编辑 `config.py`，修改第26行：
```python
self.model = "BiLSTM"  # 或 "BiLSTM_CRF" 或 "BiLSTM_CRF_BERT"
```

然后运行：
```bash
python train.py
```

#### 三模型对比训练

```bash
python run_comparison.py
```

这将依次训练三个模型并生成对比报告到 `results/compare_report.md`。

## ⚙️ 配置参数

### 基础参数 (config.py)

```python
# 模型选择
self.model = "BiLSTM"  # "BiLSTM" | "BiLSTM_CRF" | "BiLSTM_CRF_BERT"

# 训练参数
self.epochs = 20
self.batch_size = 16
self.dropout = 0.2

# LSTM参数
self.embedding_dim = 300
self.hidden_dim = 256
self.LSTM_lr = 2e-3
self.CRF_lr = 1e-3

# BERT参数
self.bert_model_name = 'bert-base-chinese'
self.bert_lr = 2e-5
self.freeze_bert = False
self.max_seq_length = 128
self.warmup_ratio = 0.1
self.weight_decay = 0.01
```

## 📊 模型对比

| 模型 | 参数量 | 编码器 | 解码器 | 特点 |
|------|--------|--------|--------|------|
| BiLSTM | 970K | BiLSTM | Softmax | 基线模型 |
| BiLSTM-CRF | 970K | BiLSTM | CRF | 利用标签依赖 |
| BiLSTM-CRF-BERT | 102M | BERT | CRF | 预训练+CRF |

## 📝 训练流程说明

### 1. BiLSTM 模型
- 使用字符嵌入 + BiLSTM编码
- Softmax分类每个位置的标签
- 损失函数: CrossEntropyLoss

### 2. BiLSTM-CRF 模型
- 使用字符嵌入 + BiLSTM编码
- CRF层建模标签转移概率
- 损失函数: CRF负对数似然

### 3. BiLSTM-CRF-BERT 模型
- 使用BERT预训练模型编码
- 处理子词对齐问题（仅首子词参与）
- CRF层序列解码
- 分层学习率：BERT (2e-5), CRF (1e-3)

## 🎯 评估指标

训练过程中会输出：
- **Precision**: 精确率
- **Recall**: 召回率
- **F1-Score**: F1分数
- **Training Loss**: 训练损失

最佳模型（基于F1）会自动保存到 `save_model/` 目录。

## 🔧 常见问题

### Q1: BERT模型下载失败？

使用国内镜像：
```bash
export HF_ENDPOINT=https://hf-mirror.com
python download_bert.py
```

或使用ModelScope：
```bash
pip install modelscope
from modelscope import snapshot_download
model_dir = snapshot_download('damo/nlp_bert_base-chinese')
```

### Q2: 显存不足？

修改 `config.py`:
```python
self.batch_size = 8  # 减小batch size
self.freeze_bert = True  # 冻结BERT参数
```

### Q3: 训练太慢？

- 减少 epochs
- 使用GPU (自动检测)
- 冻结BERT参数

### Q4: 导入错误 "No module named 'code.LSTM_CRF'"？

确保从正确的目录运行：
```bash
cd D:/AiProject/NLP-Knowledge-Graph/code/LSTM_CRF
python train.py
```

## 📈 预期性能

基于中文医疗NER任务：
- BiLSTM: F1 约 0.75-0.80
- BiLSTM-CRF: F1 约 0.80-0.85
- BiLSTM-CRF-BERT: F1 约 0.85-0.90+

## 🎓 技术要点

### 子词对齐处理
BERT使用WordPiece分词，一个汉字可能被分成多个subword。我们的处理策略：
- 仅首子词位置保留标签
- 其他子词位置 label=-100 (损失函数忽略)
- label_mask标记有效位置

### CRF层作用
- 建模标签序列依赖关系
- 避免非法标签转移 (如 I-DIS → B-SYM)
- 维特比解码获取全局最优路径

### BERT优势
- 预训练语义表示
- 双向上下文编码
- 处理多义词和复杂语义

## 📖 引用

如果使用本代码，请引用相关论文：
- BERT: Devlin et al., 2019
- CRF: Lafferty et al., 2001
- BiLSTM-CRF: Huang et al., 2015

## 📧 联系方式

如有问题，请查看：
- GitHub Issues
- 项目文档
- 代码注释

---

**祝您训练顺利！** 🎉
