from torch import nn

from utils import scaled_dot_product

class MultiHeadAttention(nn.Module):

    def __init__(self, d_model, num_heads):
        super(MultiHeadAttention,self).__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads

        self.query_linear = nn.Linear(self.d_model, self.d_k)
        self.key_linear = nn.Linear(self.d_model, self.d_k)
        self.value_linear = nn.Linear(self.d_model, self.d_k)

        self.out_linear = nn.Linear(self.d_k * num_heads, self.d_model)

        def forward(self, query, key, value):
            batch_size = query.size(0)

            query = self.query_linear(query)
            key = self.key_linear(key)
            value = self.value_linear(value)

            x, self.attention = scaled_dot_product(query, key, value, self.d_k)

            x = x.contiguous().view(batch_size, -1, self.d_k * self.num_heads)

            del query, key, value

            return self.out_linear(x)

            