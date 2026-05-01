from torch import nn
import torch

def scaled_dot_product(query, values, keys, d_k):
    #scores = query @ keys.transpose(-2, -1) / d_k ** 0.5
    scores = torch.matmul(query, keys.transpose(-2, -1)) / (d_k ** 0.5)
    attention_weights = nn.Softmax(dim=-1)(scores)
    #output = attention_weights @ values
    output = torch.matmul(attention_weights, values)
    return output, attention_weights

def layer_norm(x, eps=1e-6):
    mean = x.mean(dim=-1, keepdim=True)
    std = x.std(dim=-1, keepdim=True)
    return (x - mean) / (std + eps)