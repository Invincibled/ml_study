import time

import torch
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from config import MODELS_DIR, LEARNING_RATE, EPOCHS, LOGS_DIR
from dataset import get_dataloader
from model import InputMethodModel
from src.tokenizer import JiebaTokenizer


def train_one_epoch(model, dataloader, loss_fn, optimizer, device):
    """

    :param model:
    :param dataloader:
    :param loss_fn:
    :param optimizer:
    :param device:
    :return:  返回epoch的平均loss
    """
    model.train()
    total_loss = 0
    for inputs, targets in tqdm(dataloader, desc="训练"):
        inputs = inputs.to(device)
        targets = targets.to(device)
        # inputs.shape = [batch_size, seq_len]
        # targets.shape = [batch_size]
        # 前向传播
        outputs = model(inputs)
        loss = loss_fn(outputs, targets)

        # 反向传播
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()

        total_loss += loss.item()

    return total_loss / len(dataloader)


def train():
    # 1. 确定训练的设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # 2. 数据集
    dataset = get_dataloader()

    # 3. 加载词表
    # with open(MODELS_DIR / "vocab.txt", "r", encoding="utf-8") as f:
    #     vocab_list = [line.strip() for line in f.readlines()]
    tokenizer = JiebaTokenizer.from_vocab(MODELS_DIR / "vocab.txt")

    # 4. 模型
    # model = InputMethodModel(vocab_size=len(vocab_list)).to(device)
    model = InputMethodModel(vocab_size=tokenizer.vocab_size).to(device)

    # 5. 损失函数
    loss_fn = torch.nn.CrossEntropyLoss()

    # 6. 优化器
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    writer = SummaryWriter(log_dir=LOGS_DIR / time.strftime("%Y-%m-%d-%H-%M-%S", time.localtime()))

    # 7. 训练
    best_loss = float('inf')
    for epoch in range(1, 1 + EPOCHS):
        print("=" * 10, f"Epoch:{epoch}", "=" * 10)
        # 训练一个epoch的逻辑
        loss = train_one_epoch(model, dataset, loss_fn, optimizer, device)
        print(f"loss...{loss}")
        writer.add_scalar("loss", loss, epoch)
        # 保存模型
        if loss < best_loss:
            best_loss = loss
            torch.save(model.state_dict(), MODELS_DIR / "best.pth")
            print("保存模型成功")

    writer.close()

if __name__ == '__main__':
    train()
