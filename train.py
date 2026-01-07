import time
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
from sklearn.metrics import precision_score, recall_score, f1_score, classification_report
import sys
import os
import json
import argparse

from code.LSTM_CRF.utils.common import build_data
from code.LSTM_CRF.utils.data_lodaer import get_data
from code.LSTM_CRF.utils.bert_data_loader import get_bert_data
from code.LSTM_CRF.model.BiLSTM import NERBiLSTM
from code.LSTM_CRF.model.BiLSTM_CRF import BiLSTM_CRF
from code.LSTM_CRF.model.BERT_CRF import BiLSTM_CRF_BERT
from code.LSTM_CRF.config import Config

conf = Config()


def _parse_args():
    parser = argparse.ArgumentParser(description="Train NER models (BiLSTM / BiLSTM_CRF / BiLSTM_CRF_BERT).")
    parser.add_argument(
        "--model",
        choices=["BiLSTM", "BiLSTM_CRF", "BiLSTM_CRF_BERT"],
        help="Override Config.model for this run.",
    )
    parser.add_argument(
        "--metrics-out",
        default=None,
        help="Optional path to write training metrics as JSON.",
    )
    return parser.parse_args()


def _apply_runtime_overrides(args):
    env_model = os.environ.get("LSTM_CRF_MODEL")
    if args.model:
        conf.model = args.model
    elif env_model:
        conf.model = env_model


def get_model_and_data():
    """
    根据配置加载模型和数据

    Returns:
        model: 神经网络模型
        train_loader: 训练数据加载器
        test_loader: 测试数据加载器
        word2id: 字符到ID的映射 (仅非BERT模型使用)
    """
    # 构建数据
    datas, word2id = build_data()

    # 模型注册表
    models = {
        "BiLSTM": NERBiLSTM,
        "BiLSTM_CRF": BiLSTM_CRF,
        "BiLSTM_CRF_BERT": BiLSTM_CRF_BERT
    }

    # 条件数据加载
    if 'BERT' in conf.model:
        # BERT模型使用BERT tokenizer
        train_loader, test_loader = get_bert_data()
        # BERT模型初始化
        model = models[conf.model](
            bert_model_name=conf.bert_model_name,
            dropout=conf.dropout,
            tag2id=conf.tag2id_dict,
            freeze_bert=conf.freeze_bert
        )
    else:
        # 非BERT模型使用字符级数据
        train_loader, test_loader = get_data()
        # 非BERT模型初始化
        model = models[conf.model](
            embedding_dim=conf.embedding_dim,
            hidden_dim=conf.hidden_dim,
            dropout=conf.dropout,
            word2id=word2id,
            tag2id=conf.tag2id_dict
        )

    # 移动模型到设备
    model = model.to(conf.device)

    return model, train_loader, test_loader, word2id


def get_optimizer(model):
    """
    根据模型类型配置优化器

    Args:
        model: 神经网络模型

    Returns:
        optimizer: AdamW优化器
    """
    if 'BERT' in conf.model:
        # BERT模型: 分层学习率
        # BERT编码器使用较小的学习率
        bert_params = list(model.bert.parameters())
        # 其他层(fc, crf)使用较大的学习率
        other_params = [p for n, p in model.named_parameters() if 'bert' not in n]

        optimizer = optim.AdamW([
            {'params': bert_params, 'lr': conf.bert_lr},
            {'params': other_params, 'lr': conf.CRF_lr, 'weight_decay': conf.weight_decay}
        ])
    else:
        # 非BERT模型: 统一学习率
        optimizer = optim.AdamW(model.parameters(), lr=conf.LSTM_lr)

    return optimizer


def train_epoch(model, train_loader, optimizer, criterion, device, is_crf_model, is_bert_model):
    """
    训练一个epoch

    Args:
        model: 神经网络模型
        train_loader: 训练数据加载器
        optimizer: 优化器
        criterion: 损失函数 (仅BiLSTM使用)
        device: 设备
        is_crf_model: 是否为CRF模型
        is_bert_model: 是否为BERT模型

    Returns:
        avg_loss: 平均损失
    """
    model.train()
    total_loss = 0
    batch_count = 0

    for batch_idx, batch in enumerate(tqdm(train_loader, desc='Training')):
        # 清零梯度
        optimizer.zero_grad()

        if is_bert_model:
            # BERT模型: batch = (input_ids, attention_mask, labels, label_mask)
            input_ids, attention_mask, labels, label_mask = batch
            input_ids = input_ids.to(device)
            attention_mask = attention_mask.to(device)
            labels = labels.to(device)
            label_mask = label_mask.to(device)

            # CRF损失
            loss = model.get_likehood(input_ids, label_mask, labels, attention_mask).mean()

        elif is_crf_model:
            # BiLSTM_CRF模型: batch = (input_ids, labels, attention_mask)
            input_ids, labels, attention_mask = batch
            input_ids = input_ids.to(device)
            labels = labels.to(device)
            attention_mask = attention_mask.to(device)

            # CRF损失
            loss = model.get_likehood(input_ids, attention_mask, labels).mean()

        else:
            # BiLSTM模型: batch = (input_ids, labels, attention_mask)
            input_ids, labels, attention_mask = batch
            input_ids = input_ids.to(device)
            labels = labels.to(device)
            attention_mask = attention_mask.to(device)

            # 前向传播
            logits = model(input_ids, attention_mask)
            # CrossEntropy损失
            logits = logits.view(-1, len(conf.tag2id_dict))
            labels = labels.view(-1)
            loss = criterion(logits, labels)

        # 反向传播
        loss.backward()

        # 梯度裁剪 (防止梯度爆炸)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)

        # 更新参数
        optimizer.step()

        total_loss += loss.item()
        batch_count += 1

        # 定期打印loss
        if batch_idx % 100 == 0 and batch_idx > 0:
            print(f'  Batch {batch_idx}, Loss: {loss.item():.4f}')

    avg_loss = total_loss / batch_count
    return avg_loss


def evaluate(model, test_loader, device, is_crf_model, is_bert_model):
    """
    评估模型性能

    Args:
        model: 神经网络模型
        test_loader: 测试数据加载器
        device: 设备
        is_crf_model: 是否为CRF模型
        is_bert_model: 是否为BERT模型

    Returns:
        precision: 精确率
        recall: 召回率
        f1: F1分数
        report: 分类报告
    """
    model.eval()
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for batch in tqdm(test_loader, desc='Evaluating'):
            if is_bert_model:
                # BERT模型
                input_ids, attention_mask, labels, label_mask = batch
                input_ids = input_ids.to(device)
                attention_mask = attention_mask.to(device)
                labels = labels.to(device)
                label_mask = label_mask.to(device)

                # CRF解码
                preds = model(input_ids, label_mask, attention_mask)

                # 处理每个样本
                for pred, label, mask in zip(preds, labels.tolist(), label_mask.tolist()):
                    # 重要：BiLSTM_CRF_BERT在模型内部已按label_mask(首子词)压缩为“字级序列”再CRF解码
                    # 因此 pred 的长度对应 mask==1 的位置数量，不再与原始 seq_len 对齐。
                    keep_indices = [i for i, m in enumerate(mask) if m == 1]
                    packed_label = [label[i] for i in keep_indices if label[i] != -100]

                    valid_len = min(len(pred), len(packed_label))
                    all_preds.extend(pred[:valid_len])
                    all_labels.extend(packed_label[:valid_len])

            elif is_crf_model:
                # BiLSTM_CRF模型
                input_ids, labels, attention_mask = batch
                input_ids = input_ids.to(device)
                labels = labels.to(device)
                attention_mask = attention_mask.to(device)

                # CRF解码
                preds = model(input_ids, attention_mask)

                # 处理每个样本
                for pred, label in zip(preds, labels.tolist()):
                    # 移除padding (标签11为PAD)
                    valid_indices = [i for i, l in enumerate(label) if l != 11]
                    valid_pred = [pred[i] for i in valid_indices if i < len(pred)]
                    valid_label = [label[i] for i in valid_indices]

                    all_preds.extend(valid_pred[:len(valid_label)])
                    all_labels.extend(valid_label)

            else:
                # BiLSTM模型
                input_ids, labels, attention_mask = batch
                input_ids = input_ids.to(device)
                labels = labels.to(device)
                attention_mask = attention_mask.to(device)

                # 前向传播
                logits = model(input_ids, attention_mask)
                preds = torch.argmax(logits, dim=-1)

                # 处理每个样本
                for pred, label in zip(preds.tolist(), labels.tolist()):
                    # 移除padding
                    valid_indices = [i for i, l in enumerate(label) if l != 11]
                    valid_pred = [pred[i] for i in valid_indices if i < len(pred)]
                    valid_label = [label[i] for i in valid_indices]

                    all_preds.extend(valid_pred[:len(valid_label)])
                    all_labels.extend(valid_label)

    # 计算指标
    precision = precision_score(all_labels, all_preds, average='macro', zero_division=0)
    recall = recall_score(all_labels, all_preds, average='macro', zero_division=0)
    f1 = f1_score(all_labels, all_preds, average='macro', zero_division=0)
    report = classification_report(all_labels, all_preds, digits=4, zero_division=0)

    return precision, recall, f1, report


def train():
    """主训练函数"""
    print(f"{'='*60}")
    print(f"模型训练: {conf.model}")
    print(f"设备: {conf.device}")
    print(f"{'='*60}\n")

    # 加载模型和数据
    model, train_loader, test_loader, word2id = get_model_and_data()
    print(f"模型加载完成: {model.name}")
    print(f"训练集批次数: {len(train_loader)}")
    print(f"测试集批次数: {len(test_loader)}\n")

    # 配置优化器
    optimizer = get_optimizer(model)

    # 损失函数 (仅BiLSTM使用)
    criterion = nn.CrossEntropyLoss()

    # 判断模型类型
    is_crf_model = 'CRF' in model.name
    is_bert_model = 'BERT' in model.name

    # 训练
    start_time = time.time()
    best_f1 = -1.0
    epoch_metrics = []

    for epoch in range(conf.epochs):
        print(f"\n{'='*60}")
        print(f"Epoch {epoch + 1}/{conf.epochs}")
        print(f"{'='*60}")

        # 训练一个epoch
        avg_loss = train_epoch(model, train_loader, optimizer, criterion,
                                conf.device, is_crf_model, is_bert_model)

        # 评估
        precision, recall, f1, report = evaluate(model, test_loader, conf.device,
                                                   is_crf_model, is_bert_model)

        print(f"\nEpoch {epoch + 1} Results:")
        print(f"  Train Loss: {avg_loss:.4f}")
        print(f"  Precision:  {precision:.4f}")
        print(f"  Recall:     {recall:.4f}")
        print(f"  F1-score:   {f1:.4f}")

        epoch_metrics.append(
            {
                "epoch": epoch + 1,
                "train_loss": float(avg_loss),
                "precision": float(precision),
                "recall": float(recall),
                "f1": float(f1),
                "best_f1": float(max(best_f1, f1)),
            }
        )

        # 保存最佳模型
        if f1 > best_f1:
            best_f1 = f1
            model_path = f'save_model/{conf.model}.pth'
            os.makedirs(os.path.dirname(model_path), exist_ok=True)
            torch.save(model.state_dict(), model_path)
            print(f"\n  ✓ 最佳模型已保存: {model_path} (F1: {f1:.4f})")

            # 打印详细报告
            print(f"\n详细分类报告:")
            print(report)

    # 训练完成
    end_time = time.time()
    print(f"\n{'='*60}")
    print(f"训练完成!")
    print(f"总耗时: {end_time - start_time:.2f}秒")
    print(f"最佳F1: {best_f1:.4f}")
    print(f"{'='*60}\n")

    return {
        "model": conf.model,
        "train_time": float(end_time - start_time),
        "best_f1": float(best_f1),
        "epochs": int(conf.epochs),
        "epoch_metrics": epoch_metrics,
    }


if __name__ == '__main__':
    args = _parse_args()
    _apply_runtime_overrides(args)
    metrics = train()

    if args.metrics_out:
        os.makedirs(os.path.dirname(args.metrics_out) or ".", exist_ok=True)
        with open(args.metrics_out, "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2, ensure_ascii=False)
