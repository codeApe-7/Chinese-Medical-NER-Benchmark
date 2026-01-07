"""
快速验证脚本 - 验证三个模型可以正常初始化和前向传播
"""
import os
import sys
import torch

current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.insert(0, current_dir)

from config import Config
from utils.common import build_data
from utils.data_lodaer import get_data
from utils.bert_data_loader import get_bert_data
from model.BiLSTM import NERBiLSTM
from model.BiLSTM_CRF import BiLSTM_CRF
from model.BERT_CRF import BiLSTM_CRF_BERT


def test_bilstm():
    """测试BiLSTM模型"""
    print("\n" + "="*60)
    print("测试 BiLSTM 模型")
    print("="*60)

    conf = Config()
    datas, word2id = build_data()

    model = NERBiLSTM(
        embedding_dim=conf.embedding_dim,
        hidden_dim=conf.hidden_dim,
        dropout=conf.dropout,
        word2id=word2id,
        tag2id=conf.tag2id_dict
    )

    print(f"[OK] Model instantiated: {model.model_name}")
    print(f"  Parameters: {sum(p.numel() for p in model.parameters()):,}")

    # 测试前向传播
    train_loader, _ = get_data()
    batch = next(iter(train_loader))
    x, y, mask = batch

    with torch.no_grad():
        output = model(x, mask)

    print(f"[OK] Forward pass successful")
    print(f"  输入形状: {x.shape}")
    print(f"  输出形状: {output.shape}")

    return True


def test_bilstm_crf():
    """测试BiLSTM_CRF模型"""
    print("\n" + "="*60)
    print("测试 BiLSTM_CRF 模型")
    print("="*60)

    conf = Config()
    datas, word2id = build_data()

    model = BiLSTM_CRF(
        embedding_dim=conf.embedding_dim,
        hidden_dim=conf.hidden_dim,
        dropout=conf.dropout,
        word2id=word2id,
        tag2id=conf.tag2id_dict
    )

    print(f"[OK] 模型实例化成功: {model.name}")
    print(f"  参数量: {sum(p.numel() for p in model.parameters()):,}")

    # 测试前向传播
    train_loader, _ = get_data()
    batch = next(iter(train_loader))
    x, y, mask = batch

    with torch.no_grad():
        output = model(x, mask)

    print(f"[OK] 前向传播(CRF解码)成功")
    print(f"  输入形状: {x.shape}")
    print(f"  输出(路径)长度: {len(output)}")

    # 测试损失计算
    loss = model.get_likehood(x, mask, y).mean()
    print(f"[OK] 损失计算成功")
    print(f"  Loss: {loss.item():.4f}")

    return True


def test_bilstm_crf_bert():
    """测试BiLSTM_CRF_BERT模型"""
    print("\n" + "="*60)
    print("测试 BiLSTM_CRF_BERT 模型")
    print("="*60)

    conf = Config()

    model = BiLSTM_CRF_BERT(
        bert_model_name=conf.bert_model_name,
        dropout=conf.dropout,
        tag2id=conf.tag2id_dict,
        freeze_bert=conf.freeze_bert
    )

    print(f"[OK] 模型实例化成功: {model.name}")
    print(f"  参数量: {sum(p.numel() for p in model.parameters()):,}")
    print(f"  BERT hidden size: {model.bert.config.hidden_size}")

    # 测试前向传播
    print("  加载BERT数据...")
    train_loader, _ = get_bert_data()
    batch = next(iter(train_loader))
    input_ids, attention_mask, labels, label_mask = batch

    with torch.no_grad():
        output = model(input_ids, label_mask, attention_mask)

    print(f"[OK] 前向传播(CRF解码)成功")
    print(f"  输入形状: {input_ids.shape}")
    print(f"  输出(路径)长度: {len(output)}")

    # 测试损失计算
    loss = model.get_likehood(input_ids, label_mask, labels, attention_mask).mean()
    print(f"[OK] 损失计算成功")
    print(f"  Loss: {loss.item():.4f}")

    return True


def main():
    """主函数"""
    print("\n" + "="*60)
    print("三模型验证测试")
    print("="*60)

    results = {}

    try:
        results['BiLSTM'] = test_bilstm()
    except Exception as e:
        print(f"[FAIL] BiLSTM测试失败: {e}")
        results['BiLSTM'] = False

    try:
        results['BiLSTM_CRF'] = test_bilstm_crf()
    except Exception as e:
        print(f"[FAIL] BiLSTM_CRF测试失败: {e}")
        results['BiLSTM_CRF'] = False

    try:
        results['BiLSTM_CRF_BERT'] = test_bilstm_crf_bert()
    except Exception as e:
        print(f"[FAIL] BiLSTM_CRF_BERT测试失败: {e}")
        import traceback
        traceback.print_exc()
        results['BiLSTM_CRF_BERT'] = False

    # 总结
    print("\n" + "="*60)
    print("验证测试总结")
    print("="*60)

    for model_name, success in results.items():
        status = "[OK] 通过" if success else "[FAIL] 失败"
        print(f"{model_name:20s} {status}")

    all_passed = all(results.values())
    print(f"\n总体结果: {'[OK] 所有模型验证通过' if all_passed else '[FAIL] 部分模型验证失败'}")

    return all_passed


if __name__ == '__main__':
    success = main()
    sys.exit(0 if success else 1)
