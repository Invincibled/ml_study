from sympy.printing.pytorch import torch
from torch import nn

from config import EMBEDDING_DIM
from config import HIDDEN_SIZE
from src.config import PADDING_INDEX


class TranslationEncoder(nn.Module):
    def __init__(self, vocab_size, padding_idx = PADDING_INDEX):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, EMBEDDING_DIM, padding_idx=padding_idx)
        self.gru = nn.GRU(EMBEDDING_DIM, HIDDEN_SIZE, batch_first=True)
        self.linear = nn.Linear(HIDDEN_SIZE, 1)


    def forward(self, input_tensor):
        embedded = self.embedding(input_tensor)
        # embedded.shape [batch_size ,seq_len]
        output, _ = self.gru(embedded)

        lengths = (input_tensor != self.embedding.padding_idx).sum(dim=1)
        last_hidden_state = output[torch.arange(output.shape[0]), lengths-1]
        return last_hidden_state


class TranslationDecoder(nn.Module):
    def __init__(self, vocab_size, padding_idx = PADDING_INDEX):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, EMBEDDING_DIM, padding_idx=padding_idx)
        self.gru = nn.GRU(EMBEDDING_DIM, HIDDEN_SIZE, batch_first=True)
        self.linear = nn.Linear(HIDDEN_SIZE, vocab_size)


    def forward(self, input_tensor, hidden_0):
        # input_tensor.shape [batch_size, seq_len(1)]
        # hidden_state.shape [1, batch_size, hidden_size]
        embedded = self.embedding(input_tensor)
        output, hidden_n = self.gru(embedded, hidden_0)
        # output.shape [batch_size, 1, hidden_size]
        out_put = self.linear(output)
        # out_put.shape [batch_size,1, vocab_size]
        return out_put, hidden_n


class TranslationModel(nn.Module):
    def __init__(self, zh_vac_size, en_vac_size, zh_padding_idx, en_padding_idx):
        super().__init__()
        self.encoder = TranslationEncoder(zh_vac_size, zh_padding_idx)
        self.decoder = TranslationDecoder(en_vac_size, en_padding_idx)