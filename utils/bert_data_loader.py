import torch
from torch.utils.data import DataLoader, Dataset
from torch.nn.utils.rnn import pad_sequence
from transformers import AutoTokenizer

import sys
import os

from code.LSTM_CRF.utils.common import build_data
from code.LSTM_CRF.config import Config

conf = Config()


class BertNerDataset(Dataset):
    """BERT NER数据集类，处理字符级标注数据"""
    def __init__(self, datas):
        """
        Args:
            datas: List[List[chars], List[tags]] - 字符列表和标签列表
        """
        super().__init__()
        self.datas = datas

    def __len__(self):
        return len(self.datas)

    def __getitem__(self, item):
        # 返回(字符列表, 标签列表)元组
        return self.datas[item]


def bert_collate_fn(batch, tokenizer, tag2id):
    """
    BERT批处理函数，处理子词对齐问题

    Args:
        batch: List[(chars, tags)] - 批次数据
        tokenizer: BERT tokenizer
        tag2id: 标签到ID的映射字典

    Returns:
        input_ids: BERT输入token IDs
        attention_mask: 注意力掩码
        labels: 对齐后的标签IDs
        label_mask: 标签掩码(仅首子词位置为1)
    """
    # 提取字符列表和标签列表
    chars_list = [data[0] for data in batch]
    tags_list = [data[1] for data in batch]

    # 使用BERT tokenizer处理字符列表
    # is_split_into_words=True告诉tokenizer输入已经是分词后的
    # padding=True自动填充到最长序列
    # truncation=True超过max_length时截断
    # return_tensors='pt'返回PyTorch张量
    encoded = tokenizer(
        chars_list,
        is_split_into_words=True,
        padding=True,
        truncation=True,
        max_length=conf.max_seq_length,
        return_tensors='pt'
    )

    input_ids = encoded['input_ids']
    attention_mask = encoded['attention_mask']

    # 处理标签对齐
    batch_labels = []
    batch_label_mask = []

    for i, tags in enumerate(tags_list):
        # 获取token到原始字符的映射
        word_ids = encoded.word_ids(batch_index=i)

        # 初始化标签序列和掩码
        labels = []
        label_mask = []

        previous_word_idx = None
        for word_idx in word_ids:
            # [CLS], [SEP], [PAD]等特殊token的word_idx为None
            if word_idx is None:
                labels.append(-100)  # 损失函数会忽略-100
                label_mask.append(0)
            # 首子词：保留真实标签
            elif word_idx != previous_word_idx:
                # 防止标签索引越界
                if word_idx < len(tags):
                    labels.append(tag2id[tags[word_idx]])
                    label_mask.append(1)
                else:
                    labels.append(-100)
                    label_mask.append(0)
            # 非首子词：设为-100
            else:
                labels.append(-100)
                label_mask.append(0)

            previous_word_idx = word_idx

        batch_labels.append(labels)
        batch_label_mask.append(label_mask)

    # 转换为张量
    labels = torch.tensor(batch_labels, dtype=torch.long)
    label_mask = torch.tensor(batch_label_mask, dtype=torch.float)

    return input_ids, attention_mask, labels, label_mask


def get_bert_data():
    """
    获取BERT数据加载器

    Returns:
        train_loader: 训练数据加载器
        test_loader: 测试数据加载器
    """
    # 加载BERT tokenizer
    tokenizer = AutoTokenizer.from_pretrained(conf.bert_model_name)

    # 获取数据
    datas, _ = build_data()

    # 划分训练集和测试集
    train_data = BertNerDataset(datas[:6200])
    test_data = BertNerDataset(datas[6200:])

    # 创建DataLoader
    # 使用lambda包装collate_fn以传递tokenizer和tag2id
    train_loader = DataLoader(
        dataset=train_data,
        batch_size=conf.batch_size,
        shuffle=True,
        collate_fn=lambda batch: bert_collate_fn(batch, tokenizer, conf.tag2id_dict),
        drop_last=False
    )

    test_loader = DataLoader(
        dataset=test_data,
        batch_size=conf.batch_size,
        shuffle=False,
        collate_fn=lambda batch: bert_collate_fn(batch, tokenizer, conf.tag2id_dict),
        drop_last=False
    )

    return train_loader, test_loader


if __name__ == '__main__':
    # 测试数据加载
    train_loader, test_loader = get_bert_data()
    print(f"训练集批次数: {len(train_loader)}")
    print(f"测试集批次数: {len(test_loader)}")

    # 测试一个批次
    for batch in train_loader:
        input_ids, attention_mask, labels, label_mask = batch
        print(f"input_ids shape: {input_ids.shape}")
        print(f"attention_mask shape: {attention_mask.shape}")
        print(f"labels shape: {labels.shape}")
        print(f"label_mask shape: {label_mask.shape}")
        break
