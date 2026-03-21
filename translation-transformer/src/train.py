import time

import torch
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from config import MODELS_DIR, LEARNING_RATE
from dataset import get_dataloader
from model import TranslationModel
from src.config import LOGS_DIR, EPOCHS
from tokenizer import ChineseTokenizer


def train_one_epoch(model, dataloader, loss_fn, optimizer, device):
    total_loss = 0
    model.train()
    for inputs, targets in tqdm(dataloader, desc="训练"):
        encoder_inputs = inputs.to(device)  # inputs shape: [batch_size, src_seq_len]
        targets = targets.to(device)  # targets shape: [batch_size, tgt_seq_len]
        decoder_inputs = targets[:, :-1]  # decoder_inputs shape: [batch_size, tgt_seq_len-1]
        decoder_targets = targets[:, 1:]  # decoder_targets shape: [batch_size, tgt_seq_len-1]

        # 前向传播
        src_pad_mask = (encoder_inputs == model.zh_embedding.padding_idx)
        tgt_mask = model.transformer.generate_square_subsequent_mask(decoder_inputs.shape[1])
        decoder_outputs = model.forward(encoder_inputs, decoder_inputs, src_pad_mask, tgt_mask)

        # 计算loss
        loss = loss_fn(decoder_outputs.reshape(-1, decoder_outputs.shape[-1]), decoder_targets.reshape(-1))

        # 反向传播
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        total_loss += loss.item()
    return total_loss / len(dataloader)


def train():
    # 设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    # 数据
    dataloader = get_dataloader()

    # 分词器
    zh_tokenizer = ChineseTokenizer.from_vocab(MODELS_DIR / 'zh_vocab.txt')
    en_tokenizer = ChineseTokenizer.from_vocab(MODELS_DIR / 'en_vocab.txt')

    # 模型
    model = TranslationModel(zh_tokenizer.vocab_size, en_tokenizer.vocab_size, zh_tokenizer.pad_token_index,
                             en_tokenizer.pad_token_index).to(device)
    # 损失函数
    loss_fn = torch.nn.CrossEntropyLoss(ignore_index=en_tokenizer.pad_token_index)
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
