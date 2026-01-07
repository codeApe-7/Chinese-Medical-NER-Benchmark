"""
下载 bert-base-chinese 模型
支持多种下载方式：自动下载、镜像下载、手动下载
"""
import os
from transformers import BertModel, BertTokenizer

def download_bert_model():
    """下载 bert-base-chinese 模型"""
    model_name = 'bert-base-chinese'

    # 设置缓存目录（可选）
    cache_dir = os.path.join(os.path.dirname(__file__), '../pretrained_models')
    os.makedirs(cache_dir, exist_ok=True)

    print("="*60)
    print("开始下载 bert-base-chinese 模型")
    print("="*60)
    print(f"模型名称: {model_name}")
    print(f"缓存目录: {cache_dir}")
    print()

    try:
        # 方法1: 直接从 Hugging Face 下载
        print("方法1: 从 Hugging Face 官方源下载...")
        print("正在下载 Tokenizer...")
        tokenizer = BertTokenizer.from_pretrained(
            model_name,
            cache_dir=cache_dir
        )
        print("[OK] Tokenizer 下载完成")

        print("\n正在下载 BERT 模型...")
        model = BertModel.from_pretrained(
            model_name,
            cache_dir=cache_dir
        )
        print("[OK] 模型下载完成")

        # 验证
        print("\n验证模型...")
        print(f"  Config: {model.config.hidden_size} hidden size")
        print(f"  Vocab size: {tokenizer.vocab_size}")
        print(f"  参数量: {sum(p.numel() for p in model.parameters()):,}")

        print("\n" + "="*60)
        print("下载成功！")
        print("="*60)
        print(f"模型已保存到: {cache_dir}")

        return True

    except Exception as e:
        print(f"\n[FAIL] 官方源下载失败: {e}")
        print("\n尝试使用国内镜像...")
        return download_from_mirror(cache_dir)


def download_from_mirror(cache_dir):
    """从国内镜像下载"""
    model_name = 'bert-base-chinese'

    # 设置镜像源
    mirror_url = "https://hf-mirror.com"

    try:
        print(f"使用镜像: {mirror_url}")

        # 设置环境变量使用镜像
        os.environ['HF_ENDPOINT'] = mirror_url

        print("正在从镜像下载 Tokenizer...")
        tokenizer = BertTokenizer.from_pretrained(
            model_name,
            cache_dir=cache_dir,
            mirror=mirror_url
        )
        print("[OK] Tokenizer 下载完成")

        print("\n正在从镜像下载 BERT 模型...")
        model = BertModel.from_pretrained(
            model_name,
            cache_dir=cache_dir,
            mirror=mirror_url
        )
        print("[OK] 模型下载完成")

        print("\n" + "="*60)
        print("镜像下载成功！")
        print("="*60)

        return True

    except Exception as e:
        print(f"\n[FAIL] 镜像下载也失败: {e}")
        print_manual_download_guide()
        return False


def print_manual_download_guide():
    """打印手动下载指南"""
    print("\n" + "="*60)
    print("手动下载指南")
    print("="*60)
    print("""
如果自动下载失败，请手动下载：

方法1: 使用 Git LFS
-------------------
cd D:/AiProject/NLP-Knowledge-Graph/code/LSTM_CRF
mkdir -p pretrained_models
cd pretrained_models
git lfs install
git clone https://huggingface.co/bert-base-chinese

方法2: 使用国内镜像
-------------------
git clone https://hf-mirror.com/bert-base-chinese pretrained_models/bert-base-chinese

方法3: 使用 modelscope（推荐国内用户）
-------------------
pip install modelscope
from modelscope import snapshot_download
model_dir = snapshot_download('damo/nlp_bert_base-chinese')

方法4: 手动下载文件
-------------------
访问：https://huggingface.co/bert-base-chinese/tree/main
下载以下文件到 pretrained_models/bert-base-chinese/:
- config.json
- pytorch_model.bin
- tokenizer_config.json
- vocab.txt

下载后，修改代码使用本地路径：
self.bert_model_name = './pretrained_models/bert-base-chinese'
""")


if __name__ == '__main__':
    success = download_bert_model()

    if not success:
        print("\n提示: 您也可以在训练时自动下载（首次运行时会自动缓存）")
