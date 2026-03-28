import torch
from tqdm import tqdm

from config import MODELS_DIR
from model import ReviewAnalyzeModel
from dataset import get_dataloader
from src.predict import predict_batch


def evaluate(model, dataloader, device):
    correct_count = 0
    total_count = 0
    for batch in tqdm(dataloader, desc="评估"):
        labels = batch.pop('labels').tolist()
        inputs = {k: v.to(device) for k, v in batch.items()}
        batch_result_list = predict_batch(model, inputs)
        for result, target in zip(batch_result_list, labels):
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
    # tokenizer = AutoTokenizer.from_pretrained('google-bert/bert-base-chinese')

    # 3. 模型
    model = ReviewAnalyzeModel()
    model.load_state_dict(torch.load(MODELS_DIR / "best.pt"))
    print("模型加载成功")

    # 4 测试集
    test_dataset = get_dataloader(train=False)

    # 5. 评估
    acc = evaluate(model, test_dataset, device)
    print(f"acc:{acc}")


if __name__ == '__main__':
    run_evaluate()
