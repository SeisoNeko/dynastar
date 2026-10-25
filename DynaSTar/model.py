import torch
import torch.nn as nn


class PositionalEncoding(nn.Module):

    def __init__(self, hidden_dim, dropout=0.1, max_len: int = 200):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        self.position_embedding = nn.Parameter(torch.empty(max_len, hidden_dim), requires_grad=True)
        nn.init.uniform_(self.position_embedding)

    def forward(self, input_data, index=None, abs_idx=None):

        input_size = input_data.shape
        num_patches, num_feat = input_size[-2:]
        input_data = input_data.view(-1, num_patches, num_feat)
        
        if index is None:
            pe = self.position_embedding[:input_data.size(-2), :].unsqueeze(0)
        else:
            pe = self.position_embedding[index].unsqueeze(0)
        input_data = input_data + pe
        input_data = self.dropout(input_data)
        input_data = input_data.view(*input_size)
        return input_data
