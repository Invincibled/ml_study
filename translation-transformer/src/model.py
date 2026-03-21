import math

import torch
from torch import nn

from config import DIM_MODEL
from src.config import NUM_HEADS, NUM_ENCODER_LAYERS, NUM_DECODER_LAYERS, MAX_SEQ_LENGTH


# class PositionEncoding(nn.Module):
#     def __init__(self, d_model, max_len=500):
#         super().__init__()
#         self.d_model = d_model
#         self.max_len = max_len
#         pos = torch.arange(0, self.max_len, dtype=torch.float).unsqueeze(1)
#         _2i = torch.arange(0, self.d_model, step=2, dtype=torch.float)
#         div_term = torch.pow(10000, _2i / self.d_model)
#         sins = torch.sin(pos/ div_term)
#         coss = torch.cos(pos /div_term)
#         pe = torch.zeros(self.max_len, self.d_model, dtype=torch.float)
#         pe[:, 0::2] = sins
#         pe[:, 1::2] = coss
#         self.register_buffer("pe", pe)
#
#     def forward(self, x):
#         # x.shape [batch_size, seq_len, dim_model]
#         seq_len = x.shape[1]
#         part_pe = self.pe[0: seq_len]
#         # part_pe.shape: [seq_len, dim_model]
#         return x + part_pe


class PositionEncoding(nn.Module):
    def __init__(self, max_len, dim_model):
        super().__init__()
        self.pe = torch.zeros([max_len, dim_model], dtype=torch.float)
        for pos in range(max_len):
            for _2i in range(0, dim_model, 2):
                self.pe[pos, _2i] = math.sin(pos / (10000 ** (_2i / dim_model)))
                self.pe[pos, _2i + 1] = math.cos(pos / (10000 ** (_2i / dim_model)))

    def forward(self, x):
        # x.shape [batch_size, seq_len, dim_model]
        seq_len = x.shape[1]
        part_pe = self.pe[0: seq_len]
        # part_pe.shape: [seq_len, dim_model]
        return x + part_pe


class TranslationModel(nn.Module):
    def __init__(self, zh_vocab_size, en_vocab_size, zh_padding_index, en_padding_index):
        super().__init__()
        self.zh_embedding = nn.Embedding(zh_vocab_size, DIM_MODEL, padding_idx=zh_padding_index)
        self.en_embedding = nn.Embedding(en_vocab_size, DIM_MODEL, padding_idx=en_padding_index)
        # 位置编码
        self.position_encoding = PositionEncoding(MAX_SEQ_LENGTH, DIM_MODEL)
        self.transformer = nn.Transformer(d_model=DIM_MODEL,
                                          nhead=NUM_HEADS,
                                          num_encoder_layers=NUM_ENCODER_LAYERS,
                                          num_decoder_layers=NUM_DECODER_LAYERS,
                                          batch_first=True)
        self.linear = nn.Linear(in_features=DIM_MODEL, out_features=en_vocab_size)


    def forward(self, src, tgt, src_pad_mask,  tgt_mask):
        memory = self.encode(src, src_pad_mask)
        return self.decode(tgt, memory, tgt_mask, src_pad_mask)


    def encode(self, src, src_pad_mask):
        #src.shape = [batch_size, src_len[
        zh_embed = self.zh_embedding(src)
        embed = self.position_encoding(zh_embed)
        memory = self.transformer.encoder(src=embed, src_key_padding_mask = src_pad_mask)
        #memory.shape
        return memory



    def decode(self,tgt, memory, tgt_mask, memory_pad_mask):
        en_embed = self.en_embedding(tgt)
        embed = self.position_encoding(en_embed)
        out = self.transformer.decoder(tgt=embed, memory=memory, tgt_mask=tgt_mask, memory_key_padding_mask=memory_pad_mask)
        outputs = self.linear(out)
        return outputs