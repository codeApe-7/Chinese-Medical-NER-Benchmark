import torch.nn as nn
import sys
import os
from code.LSTM_CRF.utils.data_lodaer import *


class NERBiLSTM(nn.Module):
    def __init__(self, embedding_dim, hidden_dim, dropout, word2id, tag2id):
        super().__init__()
        self.name = "BiLSTM"
        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim
        self.dropout = dropout
        self.word2id = word2id
        self.tag2id = tag2id
        self.vocab_len = len(word2id)
        self.embedding = nn.Embedding(self.vocab_len, self.embedding_dim)
        self.lstm = nn.LSTM(self.embedding_dim, hidden_dim//2, batch_first=True, bidirectional=True)
        self.dropout = nn.Dropout(self.dropout)
        self.fc = nn.Linear(hidden_dim, len(tag2id))

    def forward(self, x, attention_mask):
        # embedding --> BiLSTM ---> Liner layer --->Emission score
        out = self.embedding(x)
        out, _ = self.lstm(out)
        out = self.dropout(out)
        out = torch.multiply(out, attention_mask.unsqueeze(-1))
        out = self.fc(out)
        return out


if __name__ == '__main__':
    conf = Config()
    datas, word2id = build_data()
    model = NERBiLSTM(conf.embedding_dim, conf.hidden_dim, conf.dropout, word2id, conf.tag2id_dict)
    print(model)

