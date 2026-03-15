from sympy.printing.pytorch import torch
from torch import nn

from config import EMBEDDING_DIM
from config import HIDDEN_SIZE
from src.config import PADDING_INDEX

class Attention(nn.Module):

    def forward(self, decoder_hidden, encoder_output):
        attention_score = torch.bmm(decoder_hidden, encoder_output.transpose(1,2))
        attention_weights = torch.softmax(attention_score, dim=-1)
        return torch.bmm(attention_weights, encoder_output)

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
        return output, last_hidden_state


class TranslationDecoder(nn.Module):
    def __init__(self, vocab_size, padding_idx = PADDING_INDEX):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, EMBEDDING_DIM, padding_idx=padding_idx)
        self.gru = nn.GRU(EMBEDDING_DIM, HIDDEN_SIZE, batch_first=True)
        self.attention = Attention()
        self.linear = nn.Linear(HIDDEN_SIZE * 2, vocab_size)


    def forward(self, input_tensor, hidden_0, encoder_output):
        # input_tensor.shape [batch_size, seq_len(1)]
        # hidden_state.shape [1, batch_size, hidden_size]
        embedded = self.embedding(input_tensor)
        output, hidden_n = self.gru(embedded, hidden_0)
        # output.shape [batch_size, 1, hidden_size]

        # 应用注意力机制
        context_vector = self.attention(output, encoder_output)
        # context_vector.shape [batch_size, 1, hidden_size]
        # 融合信息
        combined = torch.cat([output, context_vector], dim=-1)
        # combined.shape [batch_size, 1, hidden_size*2]

        out_put = self.linear(combined)
        # out_put.shape [batch_size,1, vocab_size]
        return out_put, hidden_n


class TranslationModel(nn.Module):
    def __init__(self, zh_vac_size, en_vac_size, zh_padding_idx, en_padding_idx):
        super().__init__()
        self.encoder = TranslationEncoder(zh_vac_size, zh_padding_idx)
        self.decoder = TranslationDecoder(en_vac_size, en_padding_idx)