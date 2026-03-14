import torch
from torch import nn

torch.device('cpu')

rnn = nn.RNN(input_size=3, hidden_size=4,batch_first=True, num_layers=2, bidirectional=True)

input = torch.randn(2, 4, 3)

output, hn = rnn(input)

print(output.shape)
print(hn.shape)