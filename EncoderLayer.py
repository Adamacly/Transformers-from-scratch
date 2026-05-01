from torch import nn
import torch

from FeedForwardNetwork import FeedForwardNetwork
from MultiHeadAttention import MultiHeadAttention
from utils import layer_norm

class EncoderLayer(nn.Module):
    def __init__(self, d_model, num_heads, d_ff):
        super(EncoderLayer, self).__init__()
        self.self_attention = MultiHeadAttention(d_model, num_heads)
        self.feed_forward = FeedForwardNetwork(d_model, d_ff)

        def forward(self, x):
            attn_output = self.self_attention(x, x, x)
            x = layer_norm(x + attn_output)

            ff_output = self.feed_forward(x)
            x = layer_norm(x + ff_output)

            return x
