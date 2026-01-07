"""
三模型对比实验脚本
运行BiLSTM, BiLSTM_CRF, BiLSTM_CRF_BERT三个模型并生成对比报告
"""
import os
import sys
import json
import time
from datetime import datetime
import subprocess
import argparse

# Add current directory to path
current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.insert(0, current_dir)

from config import Config


def _parse_args():
    parser = argparse.ArgumentParser(description="Compare BiLSTM / BiLSTM_CRF / BiLSTM_CRF_BERT training runs.")
    parser.add_argument(
        "--models",
        nargs="+",
        default=["BiLSTM", "BiLSTM_CRF", "BiLSTM_CRF_BERT"],
        help="Model names to run.",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=6 * 3600,
        help="Per-model timeout in seconds.",
    )
    parser.add_argument(
        "--results-dir",
        default=None,
        help="Directory to write comparison reports (default: <LSTM_CRF>/results).",
    )
    return parser.parse_args()


def run_model_training(model_name):
    """
    运行单个模型的训练

    Args:
        model_name: 模型名称

    Returns:
        dict: 训练结果 {model, precision, recall, f1, train_time}
    """
    print(f"\n{'='*70}")
    print(f"开始训练模型: {model_name}")
    print(f"{'='*70}\n")

    # 运行训练
    start_time = time.time()

    # 运行训练
    try:
        results_dir = ARGS.results_dir or os.path.join(current_dir, 'results')
        os.makedirs(results_dir, exist_ok=True)
        metrics_path = os.path.join(results_dir, f"metrics_{model_name}.json")

        # 为了训练过程可视化（tqdm等），不捕获输出，直接继承stdout/stderr
        result = subprocess.run(
            [sys.executable, 'train.py', '--model', model_name, '--metrics-out', metrics_path],
            cwd=current_dir,
            text=True,
            encoding='utf-8',
            timeout=ARGS.timeout
        )

        if result.returncode != 0:
            print("训练出错: train.py 返回非0退出码")
            return None

        if not os.path.exists(metrics_path):
            print(f"训练完成但未找到指标文件: {metrics_path}")
            return None

        with open(metrics_path, 'r', encoding='utf-8') as f:
            metrics = json.load(f)

        end_time = time.time()
        train_time = end_time - start_time

        epoch_metrics = metrics.get("epoch_metrics") or []
        last_epoch = epoch_metrics[-1] if epoch_metrics else {}

        result_dict = {
            'model': model_name,
            'precision': float(last_epoch.get("precision", 0.0)),
            'recall': float(last_epoch.get("recall", 0.0)),
            'f1': float(metrics.get("best_f1", last_epoch.get("f1", 0.0))),
            'train_time': float(metrics.get("train_time", train_time))
        }

        print(f"\n训练完成:")
        print(f"  Precision: {result_dict['precision']:.4f}")
        print(f"  Recall:    {result_dict['recall']:.4f}")
        print(f"  F1:        {result_dict['f1']:.4f}")
        print(f"  耗时:      {train_time:.2f}秒")

        return result_dict

    except Exception as e:
        print(f"训练失败: {e}")
        return None


def generate_comparison_report(results):
    """
    生成对比报告

    Args:
        results: List[dict] 训练结果列表
    """
    # 创建results目录
    results_dir = ARGS.results_dir or os.path.join(current_dir, 'results')
    os.makedirs(results_dir, exist_ok=True)

    # 生成Markdown报告
    report_path = os.path.join(results_dir, 'compare_report.md')

    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("# BiLSTM-CRF-BERT三模型对比实验报告\n\n")
        f.write(f"**实验时间**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        f.write("## 实验概述\n\n")
        f.write("本实验对比了三种命名实体识别(NER)模型在中文医疗文本上的性能:\n\n")
        f.write("1. **BiLSTM**: 基线模型，使用双向LSTM编码\n")
        f.write("2. **BiLSTM+CRF**: BiLSTM加CRF层，利用标签间依赖关系\n")
        f.write("3. **BERT+CRF**: 使用BERT预训练模型编码 + CRF解码\n\n")

        f.write("## 实验结果\n\n")
        f.write("| 模型 | Precision | Recall | F1-Score | 训练时间(秒) |\n")
        f.write("|------|-----------|--------|----------|-------------|\n")

        for result in results:
            if result:
                f.write(f"| {result['model']} | {result['precision']:.4f} | "
                       f"{result['recall']:.4f} | {result['f1']:.4f} | "
                       f"{result['train_time']:.2f} |\n")

        f.write("\n## 结果分析\n\n")

        # 找出最佳模型
        valid_results = [r for r in results if r is not None]
        if valid_results:
            best_model = max(valid_results, key=lambda x: x['f1'])
            f.write(f"### 最佳模型\n\n")
            f.write(f"**{best_model['model']}** 取得了最佳F1分数: **{best_model['f1']:.4f}**\n\n")

            f.write("### 性能对比\n\n")
            bilstm_result = next((r for r in valid_results if r['model'] == 'BiLSTM'), None)

            if bilstm_result:
                for result in valid_results:
                    if result['model'] != 'BiLSTM':
                        if bilstm_result['f1'] == 0:
                            f.write(f"- **{result['model']}** 相比BiLSTM基线提升: **N/A (baseline F1=0)**\n")
                        else:
                            f1_improvement = ((result['f1'] - bilstm_result['f1']) / bilstm_result['f1']) * 100
                            f.write(f"- **{result['model']}** 相比BiLSTM基线提升: "
                                   f"**{f1_improvement:+.2f}%**\n")

        f.write("\n## 结论\n\n")
        f.write("1. CRF层能够利用标签序列依赖关系，提升序列标注性能\n")
        f.write("2. BERT预训练模型提供了更强的语义表示能力\n")
        if valid_results:
            best_model = max(valid_results, key=lambda x: x['f1'])
            f.write(f"3. 本次实验最佳模型为 **{best_model['model']}**（F1: **{best_model['f1']:.4f}**）\n\n")
        else:
            f.write("3. 本次实验无有效结果，无法得出最佳模型\n\n")

        f.write("## 配置参数\n\n")
        f.write("```python\n")
        f.write("epochs = 20\n")
        f.write("batch_size = 16\n")
        f.write("LSTM_lr = 2e-3\n")
        f.write("CRF_lr = 1e-3\n")
        f.write("bert_lr = 2e-5\n")
        f.write("embedding_dim = 300\n")
        f.write("hidden_dim = 256\n")
        f.write("dropout = 0.2\n")
        f.write("```\n")

    print(f"\n✓ 对比报告已生成: {report_path}")

    # 同时生成JSON格式
    json_path = os.path.join(results_dir, 'compare_report.json')
    valid_results = [r for r in results if r is not None]
    best_model = max(valid_results, key=lambda x: x['f1']) if valid_results else None
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump({
            'experiment_time': datetime.now().isoformat(),
            'results': valid_results,
            'best_model': best_model['model'] if best_model else None,
            'best_f1': best_model['f1'] if best_model else None
        }, f, indent=2, ensure_ascii=False)

    print(f"✓ JSON报告已生成: {json_path}")

    # 生成可视化图表（如果安装了matplotlib）
    if valid_results:
        try:
            import matplotlib.pyplot as plt

            models = [r["model"] for r in valid_results]
            f1s = [r["f1"] for r in valid_results]
            train_times = [r["train_time"] for r in valid_results]

            fig, axes = plt.subplots(1, 2, figsize=(12, 4))

            axes[0].bar(models, f1s)
            axes[0].set_title("F1-Score")
            axes[0].set_ylim(0, max(1.0, max(f1s) * 1.1))
            axes[0].tick_params(axis="x", rotation=20)

            axes[1].bar(models, train_times)
            axes[1].set_title("Training Time (s)")
            axes[1].tick_params(axis="x", rotation=20)

            fig.tight_layout()
            plot_path = os.path.join(results_dir, "compare_plot.png")
            fig.savefig(plot_path, dpi=150)
            plt.close(fig)

            print(f"✓ 对比图已生成: {plot_path}")
        except Exception as e:
            print(f"⚠ 跳过图表生成: {e}")


def main():
    """主函数"""
    print("="*70)
    print("BiLSTM-CRF-BERT三模型对比实验")
    print("="*70)

    results = []

    for model_name in ARGS.models:
        result = run_model_training(model_name)
        if result:
            results.append(result)
        else:
            print(f"\n⚠ 模型 {model_name} 训练失败，跳过")

    if results:
        print(f"\n{'='*70}")
        print("所有模型训练完成，生成对比报告...")
        print(f"{'='*70}")
        generate_comparison_report(results)
    else:
        print("\n所有模型训练均失败，无法生成报告")


if __name__ == '__main__':
    ARGS = _parse_args()
    main()
