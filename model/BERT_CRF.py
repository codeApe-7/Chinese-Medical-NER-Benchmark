import torch
import torch.nn as nn
from transformers import BertModel
from TorchCRF import CRF
from code.LSTM_CRF.config import Config


class BiLSTM_CRF_BERT(nn.Module):
    """BiLSTM-CRF-BERT模型: 使用BERT作为编码器 + CRF进行序列标注"""

    def __init__(self, bert_model_name, dropout, tag2id, freeze_bert=False):
        """
        Args:
            bert_model_name (str): BERT模型名称，如'bert-base-chinese'
            dropout (float): Dropout概率
            tag2id (dict): 标签到ID的映射字典
            freeze_bert (bool): 是否冻结BERT参数
        """
        super().__init__()
        self.name = "BiLSTM_CRF_BERT"
        self.model_name = "BiLSTM_CRF_BERT"
        self.tag2id = tag2id
        self.tagset_size = len(tag2id)

        # 加载预训练BERT模型
        self.bert = BertModel.from_pretrained(bert_model_name)

        # 可选: 冻结BERT参数以减少显存占用和加速训练
        if freeze_bert:
            for param in self.bert.parameters():
                param.requires_grad = False

        # Dropout层
        self.dropout = nn.Dropout(dropout)

        # 线性映射层: BERT hidden_size (768) -> 标签空间
        self.fc = nn.Linear(self.bert.config.hidden_size, self.tagset_size)

        # CRF层
        self.crf = CRF(self.tagset_size)

    def _pack_by_label_mask(self, emissions, label_mask, tags=None):
        """
        将BERT子词级别的emissions按label_mask(首子词位置为1)压缩成“字符级”序列。

        目的：CRF的mask通常要求从序列起始连续为True（padding在尾部为False）。
        直接使用跳跃的label_mask作为CRF mask会导致训练/解码不稳定或错误截断。

        Args:
            emissions: (batch_size, seq_len, num_tags)
            label_mask: (batch_size, seq_len) float/bool，首子词位置为1，其它为0
            tags: (batch_size, seq_len) 可选，对齐后的标签（非首子词通常为-100）

        Returns:
            packed_emissions: (batch_size, max_char_len, num_tags)
            packed_mask: (batch_size, max_char_len) bool，连续有效位
            packed_tags: (batch_size, max_char_len) or None
        """
        keep = label_mask.bool()
        lengths = keep.sum(dim=1).to(torch.long)
        batch_size, _, num_tags = emissions.shape

        max_len = int(lengths.max().item()) if batch_size > 0 else 0
        if max_len == 0:
            packed_emissions = emissions[:, :0, :]
            packed_mask = keep[:, :0]
            packed_tags = tags[:, :0] if tags is not None else None
            return packed_emissions, packed_mask, packed_tags

        packed_emissions = emissions.new_zeros((batch_size, max_len, num_tags))
        packed_mask = torch.zeros((batch_size, max_len), dtype=torch.bool, device=emissions.device)
        packed_tags = None
        if tags is not None:
            packed_tags = tags.new_zeros((batch_size, max_len))

        for batch_index in range(batch_size):
            indices = torch.nonzero(keep[batch_index], as_tuple=False).squeeze(1)
            seq_len = int(indices.numel())
            if seq_len == 0:
                continue

            packed_emissions[batch_index, :seq_len] = emissions[batch_index].index_select(0, indices)
            packed_mask[batch_index, :seq_len] = True
            if packed_tags is not None:
                packed_tags[batch_index, :seq_len] = tags[batch_index].index_select(0, indices)

        return packed_emissions, packed_mask, packed_tags

    def get_emissions(self, input_ids, attention_mask=None):
        """
        获取BERT编码后的发射分数

        Args:
            input_ids: BERT输入token IDs, shape (batch_size, seq_len)
            attention_mask: 注意力掩码, shape (batch_size, seq_len)

        Returns:
            emissions: 发射分数, shape (batch_size, seq_len, num_tags)
        """
        # BERT编码
        bert_output = self.bert(input_ids=input_ids, attention_mask=attention_mask)

        # 取最后一层隐藏状态
        sequence_output = bert_output.last_hidden_state  # (batch_size, seq_len, 768)

        # Dropout
        sequence_output = self.dropout(sequence_output)

        # 线性映射到标签空间
        emissions = self.fc(sequence_output)  # (batch_size, seq_len, num_tags)

        return emissions

    def forward(self, input_ids, label_mask, attention_mask=None):
        """
        前向传播 - CRF解码获取最优标签序列

        Args:
            input_ids: BERT输入token IDs, shape (batch_size, seq_len)
            label_mask: 标签掩码(仅首子词位置为1), shape (batch_size, seq_len)
            attention_mask: 注意力掩码, shape (batch_size, seq_len)

        Returns:
            best_paths: 最优标签序列, List[List[int]]
        """
        # 获取发射分数
        emissions = self.get_emissions(input_ids, attention_mask)

        # 压缩到字符级序列（保证CRF mask连续有效）
        emissions, crf_mask, _ = self._pack_by_label_mask(emissions, label_mask)

        # CRF维特比解码
        best_paths = self.crf.viterbi_decode(emissions, crf_mask)

        return best_paths

    def get_likehood(self, input_ids, label_mask, tags, attention_mask=None):
        """
        计算CRF负对数似然损失

        Args:
            input_ids: BERT输入token IDs, shape (batch_size, seq_len)
            label_mask: 标签掩码(仅首子词位置为1), shape (batch_size, seq_len)
            tags: 真实标签序列, shape (batch_size, seq_len)
            attention_mask: 注意力掩码, shape (batch_size, seq_len)

        Returns:
            loss: CRF负对数似然损失
        """
        # 获取发射分数
        emissions = self.get_emissions(input_ids, attention_mask)

        # 将-100替换为0（CRF会通过mask忽略这些位置）
        tags_cleaned = tags.clone()
        tags_cleaned[tags == -100] = 0

        # 压缩到字符级序列（保证CRF mask连续有效）
        emissions, crf_mask, tags_cleaned = self._pack_by_label_mask(emissions, label_mask, tags_cleaned)

        # 计算CRF负对数似然
        # TorchCRF返回的是对数似然，取负值作为损失
        log_likelihood = self.crf(emissions, tags_cleaned, mask=crf_mask)

        return -log_likelihood


if __name__ == '__main__':
    # 测试模型实例化
    conf = Config()
    model = BiLSTM_CRF_BERT(
        bert_model_name=conf.bert_model_name,
        dropout=conf.dropout,
        tag2id=conf.tag2id_dict,
        freeze_bert=conf.freeze_bert
    )
    print(f"模型名称: {model.name}")
    print(f"标签数量: {model.tagset_size}")
    print(f"BERT hidden size: {model.bert.config.hidden_size}")
    print("模型实例化成功!")
