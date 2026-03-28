from torch import nn
from transformers import AutoModel

class ReviewAnalyzeModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.bert = AutoModel.from_pretrained('google-bert/bert-base-chinese')
        self.linear = nn.Linear(self.bert.config.hidden_size, 1)


    def forward(self, input_ids, token_type_ids, attention_mask):

        output = self.bert(input_ids, attention_mask, token_type_ids)

        last_hidden_state = output.last_hidden_state

        cls_hidden_state = last_hidden_state[:, 0, :]

        out_put = self.linear(cls_hidden_state).squeeze(-1)
        #out_put.shape = (batch_size)
        return out_put
