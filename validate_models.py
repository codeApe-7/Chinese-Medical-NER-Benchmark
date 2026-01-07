"""
简化版模型验证脚本 - 使用绝对导入路径
"""
import sys
import os

# 将项目根目录添加到路径
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

import torch

def test_all_models():
    """测试所有三个模型"""
    print("="*60)
    print("BiLSTM-CRF-BERT 三模型验证测试")
    print("="*60)

    # 测试导入
    print("\n[1/4] 测试模块导入...")
    try:
        from code.LSTM_CRF.config import Config
        from code.LSTM_CRF.utils.common import build_data
        from code.LSTM_CRF.utils.data_lodaer import get_data
        from code.LSTM_CRF.utils.bert_data_loader import get_bert_data
        from code.LSTM_CRF.model.BiLSTM import NERBiLSTM
        from code.LSTM_CRF.model.BiLSTM_CRF import BiLSTM_CRF
        from code.LSTM_CRF.model.BERT_CRF import BiLSTM_CRF_BERT
        print("[OK] 所有模块导入成功")
    except Exception as e:
        print(f"[FAIL] 导入失败: {e}")
        return False

    # 初始化配置和数据
    print("\n[2/4] 加载配置和数据...")
    try:
        conf = Config()
        datas, word2id = build_data()
        print(f"[OK] 数据加载成功，样本数: {len(datas)}")
    except Exception as e:
        print(f"[FAIL] 数据加载失败: {e}")
        return False

    results = {}

    # 测试 BiLSTM
    print("\n[3/4] 测试 BiLSTM 模型...")
    try:
        model = NERBiLSTM(
            embedding_dim=conf.embedding_dim,
            hidden_dim=conf.hidden_dim,
            dropout=conf.dropout,
            word2id=word2id,
            tag2id=conf.tag2id_dict
        )
        train_loader, _ = get_data()
        batch = next(iter(train_loader))
        x, y, mask = batch

        with torch.no_grad():
            output = model(x, mask)

        print(f"  [OK] BiLSTM 验证通过")
        print(f"      参数量: {sum(p.numel() for p in model.parameters()):,}")
        print(f"      输入: {x.shape}, 输出: {output.shape}")
        results['BiLSTM'] = True
    except Exception as e:
        print(f"  [FAIL] BiLSTM 失败: {e}")
        results['BiLSTM'] = False

    # 测试 BiLSTM_CRF
    print("\n  测试 BiLSTM_CRF 模型...")
    try:
        model = BiLSTM_CRF(
            embedding_dim=conf.embedding_dim,
            hidden_dim=conf.hidden_dim,
            dropout=conf.dropout,
            word2id=word2id,
            tag2id=conf.tag2id_dict
        )
        train_loader, _ = get_data()
        batch = next(iter(train_loader))
        x, y, mask = batch

        with torch.no_grad():
            output = model(x, mask)
            loss = model.get_likehood(x, mask, y).mean()

        print(f"  [OK] BiLSTM_CRF 验证通过")
        print(f"      参数量: {sum(p.numel() for p in model.parameters()):,}")
        print(f"      输入: {x.shape}, CRF路径: {len(output)}, Loss: {loss.item():.4f}")
        results['BiLSTM_CRF'] = True
    except Exception as e:
        print(f"  [FAIL] BiLSTM_CRF 失败: {e}")
        results['BiLSTM_CRF'] = False

    # 测试 BiLSTM_CRF_BERT
    print("\n[4/4] 测试 BiLSTM_CRF_BERT 模型...")
    try:
        model = BiLSTM_CRF_BERT(
            bert_model_name=conf.bert_model_name,
            dropout=conf.dropout,
            tag2id=conf.tag2id_dict,
            freeze_bert=conf.freeze_bert
        )
        train_loader, _ = get_bert_data()
        batch = next(iter(train_loader))
        input_ids, attention_mask, labels, label_mask = batch

        with torch.no_grad():
            output = model(input_ids, label_mask, attention_mask)
            loss = model.get_likehood(input_ids, label_mask, labels, attention_mask).mean()

        print(f"  [OK] BiLSTM_CRF_BERT 验证通过")
        print(f"      参数量: {sum(p.numel() for p in model.parameters()):,}")
        print(f"      输入: {input_ids.shape}, CRF路径: {len(output)}, Loss: {loss.item():.4f}")
        print(f"      BERT hidden size: {model.bert.config.hidden_size}")
        results['BiLSTM_CRF_BERT'] = True
    except Exception as e:
        print(f"  [FAIL] BiLSTM_CRF_BERT 失败: {e}")
        import traceback
        traceback.print_exc()
        results['BiLSTM_CRF_BERT'] = False

    # 总结
    print("\n" + "="*60)
    print("验证测试总结")
    print("="*60)
    for model_name, success in results.items():
        status = "[OK] 通过" if success else "[FAIL] 失败"
        print(f"  {model_name:20s} {status}")

    all_passed = all(results.values())
    print(f"\n总体结果: {'[OK] 所有模型验证通过' if all_passed else '[FAIL] 部分模型验证失败'}")
    print("="*60)

    return all_passed


if __name__ == '__main__':
    success = test_all_models()
    sys.exit(0 if success else 1)
