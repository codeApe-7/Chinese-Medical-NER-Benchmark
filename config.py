import os
import torch
import json

class Config:
    def __init__(self):
        # Get the LSTM_CRF module directory as base path
        base_path = os.path.dirname(os.path.abspath(__file__))
        data_dir = os.path.join(base_path, "data")

        # device
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # data
        self.train_path = os.path.join(data_dir, "train.txt")
        self.vocab_path = os.path.join(data_dir, "vocab.txt")

        # tag_dict
        tag_file = os.path.join(data_dir, "tag2id.json")
        with open(tag_file, 'r', encoding='utf-8') as f:
            self.tag2id_dict = json.load(f)
        #model parameter
        self.embedding_dim = 300
        self.hidden_dim = 256
        self.dropout = 0.2
        self.model = "BiLSTM"

        #train config
        self.epochs = 8
        self.LSTM_lr = 2e-3
        self.CRF_lr = 1e-3
        self.batch_size = 16

        # BERT相关配置
        self.bert_model_name = 'D:\AICode\mdk\code\LSTM_CRF\pretrained_models\\bert-base-chinese'
        self.bert_lr = 2e-5
        self.freeze_bert = False
        self.max_seq_length = 128
        self.warmup_ratio = 0.1
        self.weight_decay = 0.01


def check_torch_version():
    from transformers import BertModel; BertModel.from_pretrained('D:\AICode\mdk\codeKg\LSTM_CRF\pretrained_models\\bert-base-chinese'); print('BERT OK')

if __name__ == '__main__':
    check_torch_version()
