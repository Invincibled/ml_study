import time

import torch
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from config import MODELS_DIR, PADDING_INDEX, LEARNING_RATE
from dataset import get_dataloader
from model import TranslationModel
from src.config import LOGS_DIR, EPOCHS
from tokenizer import ChineseTokenizer
from tokenizer import EnglishTokenizer


def train_one_epoch(model, dataloader, loss_fn, optimizer, device):
    total_loss = 0
    model.train()
    for inputs, targets in tqdm(dataloader, desc="训练"):
        encoder_inputs = inputs.to(device)  # inputs shape: [batch_size, src_seq_len]
        targets = targets.to(device)  # targets shape: [batch_size, tgt_seq_len]
        decoder_inputs = targets[:, :-1]  # decoder_inputs shape: [batch_size, tgt_seq_len-1]
        decoder_targets = targets[:, 1:]  # decoder_targets shape: [batch_size, tgt_seq_len-1]
        # 编码阶段
        encoder_outputs, context_vector = model.encoder(encoder_inputs)
        # context_vector.shape: [batch_size, hidden_size]
        decoder_hidden = context_vector.unsqueeze(0)
        # decoder_hidden_0.shape: [1, batch_size, hidden_size]
        # 解码阶段
        decoder_outputs = []
        seq_len = decoder_targets.shape[1]
        for i in range(seq_len):
            decoder_input = decoder_inputs[:, i].unsqueeze(1)
            decoder_output, decoder_hidden = model.decoder(decoder_input, decoder_hidden, encoder_outputs)
            # decoder_output.shape: [batch_size, 1, vocab_size]
            decoder_outputs.append(decoder_output)

        # decoder_outputs.shape: [tensor(seq_len, 1, vocab_size)] -> [seq_len * batch_size, vocab_size]
        # decoder_target.shape: [batch_size, seq_len] -> [seq_len * batch_size]

        decoder_outputs = torch.cat(decoder_outputs, dim=1)
        decoder_outputs = decoder_outputs.reshape(-1, decoder_outputs.shape[-1])

        decoder_targets = decoder_targets.reshape(-1)
        loss = loss_fn(decoder_outputs, decoder_targets)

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
