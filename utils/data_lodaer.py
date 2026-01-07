import json
import torch
from torch.utils.data import DataLoader,Dataset
from torch.nn.utils.rnn import pad_sequence
import sys
import os

from code.LSTM_CRF.utils.common import *
from code.LSTM_CRF.utils.common import build_data

#datas:[sample_x, sample_y]
datas, word2id = build_data()

class NerDataset(Dataset):
    def __init__(self, datas):
        super().__init__()
        self.datas = datas
    def __len__(self):
        return len(self.datas)
    def __getitem__(self, item):
        return self.datas[item]


def collate_fn(batch):
    #init data
    x_train = [torch.tensor([word2id[char] for char in data[0]]) for data in batch]
    y_train = [torch.tensor([conf.tag2id_dict[tag] for tag in data[1]])for data in batch]
    input_ids_padded = pad_sequence(x_train,batch_first=True,padding_value=0)
    labels_padded = pad_sequence(y_train,batch_first=True,padding_value=11)
    attention_mask = (input_ids_padded != 0)
    return input_ids_padded,labels_padded,attention_mask

def get_data():
    train_data = NerDataset(datas[:6200])
    # print(train_data.datas)
    train_loader = DataLoader(dataset=train_data,
                              batch_size=conf.batch_size,
                              shuffle=True,
                              collate_fn=collate_fn,
                              drop_last=False)
    test_data = NerDataset(datas[6200:])
    test_loader = DataLoader(dataset=test_data,
                             batch_size=conf.batch_size,
                             collate_fn=collate_fn,
                             drop_last=False)
    return train_loader,test_loader

if __name__ == '__main__':
    get_data()