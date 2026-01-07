import torch
import torch.nn as nn
from TorchCRF import CRF
import sys
import os

from code.LSTM_CRF.utils.common import *
from code.LSTM_CRF.config import Config

conf = Config()
datas, word2id = build_data()
class BiLSTM_CRF(nn.Module):
    def __init__(self, embedding_dim,hidden_dim,dropout,word2id,tag2id):
        super().__init__()
        self.name = "BiLSTM_CRF"
        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim
        self.dropout = dropout
        self.word2id = word2id
        self.tag2id = tag2id
        self.vocab_len = len(word2id)
        self.tagset_size = len(tag2id)
        self.embedding = nn.Embedding(self.vocab_len, self.embedding_dim)
        self.lstm = nn.LSTM(self.embedding_dim, hidden_dim//2, batch_first=True, bidirectional=True)
        self.dropout = nn.Dropout(self.dropout)
        self.fc = nn.Linear(hidden_dim, self.tagset_size)
        self.crf = CRF(self.tagset_size)


    #get the optimal path by the CRF
    def forward(self, x,mask):
        out = self.get_lstm_liner(x)
        out = torch.multiply(out, mask.unsqueeze(-1))
        out = self.crf.viterbi_decode(out, mask)
        return out


    #get the loss by the CRF
    def get_likehood(self, x, mask, tags=None):
        out = self.get_lstm_liner(x)
        out = torch.multiply(out, mask.unsqueeze(-1))
        if tags is None:
            raise ValueError("CRF loss requires `tags` (got None).")
        return -self.crf(out, tags, mask=mask.bool())

    # get the emission  score
    def get_lstm_liner(self,x):
        out = self.embedding(x)
        out, _ = self.lstm(out)
        out = self.dropout(out)
        out = self.fc(out)
        return out
