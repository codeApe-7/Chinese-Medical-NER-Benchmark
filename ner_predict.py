import torch
from transformers import BertTokenizerFast
from code.LSTM_CRF.config import Config
from code.LSTM_CRF.utils.common import *
from model.BiLSTM import NERBiLSTM
from model.BiLSTM_CRF import BiLSTM_CRF
from model.BERT_CRF import BiLSTM_CRF_BERT
# 实例化模型
conf = Config()
datas, word2id = build_data()
models = {'BiLSTM': NERBiLSTM,
          'BiLSTM_CRF': BiLSTM_CRF,
          'BiLSTM_CRF_BERT': BiLSTM_CRF_BERT}

# 选择模型类型
MODEL_TYPE = "BiLSTM_CRF_BERT"  # 可选: "BiLSTM", "BiLSTM_CRF", "BiLSTM_CRF_BERT"

if MODEL_TYPE == "BiLSTM_CRF_BERT":
    model = models[MODEL_TYPE](conf.bert_model_name, conf.dropout, conf.tag2id_dict, conf.freeze_bert)
    model.load_state_dict(torch.load('save_model/BiLSTM_CRF_BERT.pth'))
    tokenizer = BertTokenizerFast.from_pretrained(conf.bert_model_name)
else:
    model = models[MODEL_TYPE](conf.embedding_dim, conf.hidden_dim, conf.dropout, word2id, conf.tag2id_dict)
    model.load_state_dict(torch.load('save_model/BiLSTM_CRF.pth'),strict=False)
    tokenizer = None

#id mapping the tag
id2tag = {value: key for key, value in conf.tag2id_dict.items()}


def model2test(sample):
    """预测函数 - 自动根据模型类型选择预测方式"""
    if MODEL_TYPE == "BiLSTM_CRF_BERT":
        return model2test_bert(sample)
    else:
        return model2test_lstm(sample)


def model2test_lstm(sample):
    """BiLSTM/BiLSTM_CRF模型预测"""
    # 把对应的词组添加到对应的x中。取的是已经拆分出来的数据，词典中有的数据
    x = [word2id.get(char, word2id["UNK"]) for char in sample]
    x_train = torch.tensor([x])
    mask = x_train != 0
    model.eval()
    with torch.no_grad():
        if model.name == "BiLSTM":
            pred = model(x_train, mask)
            pred = torch.argmax(pred, dim=-1).tolist()
            tags = [id2tag[i] for i in pred[0]]
        else:
            pred = model(x_train, mask)
            tags = [id2tag[i] for i in pred[0]]
        chars = list(sample)
        assert len(chars) == len(tags)
        res = extract_ents(chars, tags)
        return res


def model2test_bert(sample):
    """BiLSTM_CRF_BERT模型预测"""
    model.eval()

    # BERT分词
    encoded = tokenizer(
        sample,
        add_special_tokens=True,
        max_length=conf.max_seq_length,
        padding='max_length',
        truncation=True,
        return_tensors='pt',
        return_offsets_mapping=True
    )

    input_ids = encoded['input_ids']
    attention_mask = encoded['attention_mask']
    offset_mapping = encoded['offset_mapping'][0]

    # 字级CRF：所有非特殊token都作为一个“字/片段”参与CRF
    # offset_mapping中 (start==end) 的位置对应 [CLS]/[SEP]/[PAD]
    label_mask = (offset_mapping[:, 0] != offset_mapping[:, 1]).to(torch.float).unsqueeze(0)
    chars = [sample[start:end] for (start, end) in offset_mapping.tolist() if start != end]

    with torch.no_grad():
        pred = model(input_ids, label_mask, attention_mask)
        tags = [id2tag[i] for i in pred[0]]

    assert len(chars) == len(tags), f"chars长度{len(chars)} != tags长度{len(tags)}"
    res = extract_ents(chars, tags)
    return res




def extract_ents(chars, tags):
    ents = []
    ent = []
    ent_type = None
    # 苍	B-SIGNS
    # 白	I-SIGNS
    # ，	O
    for char, tag in zip(chars, tags):
        if tag.startswith("B"):
            if ent:
                ents.append((ent_type,"".join(ent)))
                ent = []
            ent_type = tag.split('-')[1]
            ent.append(char)
        # 2.2 如果 label 是 实体的中间和末尾 I
        elif tag.startswith("I") and ent:
            ent.append(char)
        # 2.3 label 为 O，执行 else
        else:
            if ent:
                ents.append((ent_type,"".join(ent)))
                ent = []
            ent_type = None

    return {ent: ent_type for ent_type, ent in ents}

if __name__ == '__main__':
    # 测试样例
    test_samples = [
        "该病人有轻微的胃溃疡症状",
        "患者出现胸痛、气短症状",
        "诊断为高血压和冠心病"
    ]

    print(f"当前使用模型: {MODEL_TYPE}")
    print("=" * 50)

    for sample in test_samples:
        print(f"\n输入文本: {sample}")
        result = model2test(sample)
        print(f"识别实体: {result}")
