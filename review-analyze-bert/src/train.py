import time

import torch
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
from transformers import AutoTokenizer

from config import MODELS_DIR, LEARNING_RATE
from dataset import get_dataloader
from model import ReviewAnalyzeModel
from src.config import LOGS_DIR, EPOCHS


def train_one_epoch(model, dataloader, loss_fn, optimizer, device):
    total_loss = 0
    model.train()
    for batch in tqdm(dataloader, desc="训练"):
        inputs = {k: v.to(device) for k, v in batch.items()}
        labels = inputs.pop('labels').to(dtype=torch.float)
        outputs = model(**inputs)
        loss = loss_fn(outputs, labels)
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        total_loss = total_loss + loss
    return total_loss / len(dataloader)


def train():
    # 设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    # 数据
    dataloader = get_dataloader()

    # 分词器
    tokenizer = AutoTokenizer.from_pretrained('google-bert/bert-base-chinese')

    # 模型
    model = ReviewAnalyzeModel()
    # 损失函数
    loss_fn = torch.nn.BCEWithLogitsLoss()
    # 优化器
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    # TensorBoard Writer
    writer = SummaryWriter(log_dir=LOGS_DIR / time.strftime('%Y-%m-%d_%H-%M-%S'))

    best_loss = float('inf')
    for epoch in range(1, EPOCHS + 1):
        print(f"-------------Epoch {epoch}---------------")
        loss = train_one_epoch(model, dataloader, loss_fn, optimizer, device)
        print(f"Loss: {loss:.4f}")
        writer.add_scalar("Loss", loss, epoch)
        if loss < best_loss:
            best_loss = loss
            torch.save(model.state_dict(), MODELS_DIR / 'best.pt')
            print("保存模型")
    writer.close()


if __name__ == '__main__':
    train()
