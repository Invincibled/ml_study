import torch
from tqdm import tqdm

from config import MODELS_DIR
from model import InputMethodModel
from dataset import get_dataloader
from src.predict import predict_batch
from src.tokenizer import JiebaTokenizer


def evaluate(model, dataloader, device):
    top1_acc = 0
    top5_acc = 0
    total_count = 0
    for inputs, targets in tqdm(dataloader, desc="评估"):
        inputs = inputs.to(device)
        targets = targets.tolist()
        top5_index_list = predict_batch(model, inputs)
        # zip(targets, top5_index_list)
        for target, top5_index_list in zip(targets, top5_index_list):
            total_count += 1
            if target == top5_index_list[0]:
                top1_acc += 1
            if target in top5_index_list:
                top5_acc += 1

    return top1_acc / total_count, top5_acc / total_count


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
    model = InputMethodModel(vocab_size=tokenizer.vocab_size).to(device)
    model.load_state_dict(torch.load(MODELS_DIR / "best.pth"))
    print("模型加载成功")

    # 4 测试集
    test_dataset = get_dataloader(train=False)

    # 5. 评估
    top1_acc, top5_acc = evaluate(model, test_dataset, device)
    print(f"top1_acc:{top1_acc}, top5_acc:{top5_acc}")


if __name__ == '__main__':
    run_evaluate()
