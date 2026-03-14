import torch
from tqdm import tqdm

from config import MODELS_DIR
from model import ReviewAnalyzeModel
from dataset import get_dataloader
from src.predict import predict_batch
from src.tokenizer import JiebaTokenizer


def evaluate(model, dataloader, device):
    correct_count = 0
    total_count = 0
    for inputs, targets in tqdm(dataloader, desc="评估"):
        inputs = inputs.to(device)
        targets = targets.tolist()
        batch_result_list = predict_batch(model, inputs)
        for result, target in zip(batch_result_list, targets):
            result = 1 if result > 0.5 else 0
            total_count = total_count + 1
            if result == target:
                correct_count = correct_count + 1
    return correct_count / total_count


def run_evaluate():
    # 1. 设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # 2. 词表
    # with open(MODELS_DIR / "vocab.txt", "r", encoding="utf-8") as f:
    #     vocab_list = [line.strip() for line in f.readlines()]
    # print("此表加载成功")
    tokenizer = JiebaTokenizer.from_vocab(MODELS_DIR / "vocab.txt")

    # 3. 模型
    # model = InputMethodModel(vocab_size=len(vocab_list)).to(device)
    model = ReviewAnalyzeModel(vocab_size=tokenizer.vocab_size).to(device)
    model.load_state_dict(torch.load(MODELS_DIR / "best.pt"))
    print("模型加载成功")

    # 4 测试集
    test_dataset = get_dataloader(train=False)

    # 5. 评估
    acc = evaluate(model, test_dataset, device)
    print(f"acc:{acc}")


if __name__ == '__main__':
    run_evaluate()
