from sympy.printing.pytorch import torch
from torch import nn

from config import EMBEDDING_DIM
from config import HIDDEN_SIZE
from src.config import PADDING_INDEX


class ReviewAnalyzeModel(nn.Module):
    def __init__(self, vocab_size, padding_idx = PADDING_INDEX):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, EMBEDDING_DIM, padding_idx=padding_idx)
        self.lstm = nn.LSTM(EMBEDDING_DIM, HIDDEN_SIZE, batch_first=True)
        self.linear = nn.Linear(HIDDEN_SIZE, 1)


    def forward(self, input_tensor):
        embedded = self.embedding(input_tensor)
        output, (hidden, cell) = self.lstm(embedded)
        # last_hidden = self.fc(output[:, -1, :])
        # 获取每个样本真实的最后一个token的隐藏状态
        batch_indexes = torch.arange(0, input_tensor.shape[0])

        lengths = (input_tensor != self.embedding.padding_idx).sum(dim=1)
        last_hidden = output[batch_indexes, lengths-1]
        # last_hidden.shape = (batch_size, hidden_size)
        out_put = self.linear(last_hidden).squeeze(-1)
        #out_put.shape = (batch_size)
        return out_put
