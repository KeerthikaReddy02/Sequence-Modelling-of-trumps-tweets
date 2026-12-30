import torch
import numpy as np
import torch.nn as nn

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# For the use case of tweet generation, we do not need an encoder-decoder architecture.
# We can use a simpler architecture that only uses the decoder part of the transformer model.
# This is because we are only interested in generating the next token in the sequence given the previous tokens.
# This is similar to the architecture used in GPT-1 model, which is a transformer-based language model that uses only the decoder part of the transformer model.


'''
The below class implements Positional Encoding

This is implemented to ensure that the model has 
information about the position of each token in the sequence.

The same formula as taught in Week 8, Slide 51 of the course is used here.
PE(pos, 2i) = sin(pos / 10000^(2i / d_model))
PE(pos, 2i + 1) = cos(pos / 10000^(2i / d_model))
'''
class PositionalEncoding(nn.Module):
    def __init__(self, embed_size, max_len=1000):
        super(PositionalEncoding, self).__init__()
        self.embed_size = embed_size
        self.num_rows = max_len
        self.num_cols = embed_size

        pe = torch.zeros(self.num_rows, self.num_cols)
        self.build_positional_encoding(pe)
        
        # Register as buffer so model.to(device) moves it to GPU automatically
        self.register_buffer('pe', pe)

    def build_positional_encoding(self, pe):
        for pos in range(self.num_rows):
            for i in range(self.num_cols):
                if i % 2 == 0:
                    pe[pos, i] = np.sin(pos / (10000 ** (2*(i//2) / self.embed_size))) # We do i//2 because we want each pair of sine and cosine to have the same frequency, so we divide i by 2 to get the correct index for the frequency.
                else:
                    pe[pos, i] = np.cos(pos / (10000 ** (2*(i//2) / self.embed_size)))

    def forward(self, x):
        x = x + self.pe[:x.size(1), :]
        return x


'''
The below class implements Multi-Head Attention.
Where,
    - embed_size - dimensionality of the vectors used to represent each token
    - num_heads - how many parallel attention mechanisms

1. The input is first projected into queries, keys, and values using linear layers.
2. The queries, keys, and values are then split into multiple heads.
3. Self-attention is applied to each head separately. The formula used is from Week 8, Slide 48 of the course:
        z = softmax(Q K^T / sqrt(d_k))V
    Masking is applied to ensure that the model does not see future tokens in the sequence. (Week 9, Slide 53)
4. The outputs of all heads are concatenated and passed through a final linear layer to produce the final output.
'''
class MultiHeadAttention(nn.Module):
    def __init__(self, embed_size, num_heads):
        super(MultiHeadAttention, self).__init__()
        self.embed_size = embed_size
        self.num_heads = num_heads
        self.head_dim = embed_size // num_heads

        self.values_linear = nn.Linear(embed_size, embed_size, bias=False)
        self.keys_linear = nn.Linear(embed_size, embed_size, bias=False)
        self.queries_linear = nn.Linear(embed_size, embed_size, bias=False)

        self.fc_out = nn.Linear(num_heads * self.head_dim, embed_size)

    def self_attention(self, queries, keys, values, mask=None):
        z = torch.matmul(queries, keys.transpose(-2, -1))/np.sqrt(self.head_dim)
        if mask is not None:
            z = z.masked_fill(mask == 0, float('-inf'))
        z = torch.softmax(z, dim=-1)
        z = torch.matmul(z, values)
        return z

    def split_head(self, x):
        # We split the embedding into multiple heads.
        # Each head will still get the entire sequence of character indices but with reduced dimensions.
        # Each head will learn different features (of size head_dim) from the input sequence.
        batch_size, seq_length, embed_size = x.size()
        x = x.view(batch_size, seq_length, self.num_heads, self.head_dim)
        x = x.transpose(1, 2)  # Change shape to (batch_size, num_heads, seq_length, head_dim)
        return x

    def combine_heads(self, x):
        # Concatenate the heads together after self attention.
        batch_size, num_heads, seq_length, head_dim = x.size()
        x = x.transpose(1, 2)  # Change shape to (batch_size, seq_length, num_heads, head_dim)
        x = x.contiguous().view(batch_size, seq_length, self.embed_size)  # Change shape to (batch_size, seq_length, embed_size)
        return x

    def forward(self, queries, keys, values, mask=None):
        # Split the embedding into multiple heads
        values = self.split_head(self.values_linear(values))
        keys = self.split_head(self.keys_linear(keys))
        queries = self.split_head(self.queries_linear(queries))

        # Apply self attention
        attention = self.self_attention(queries, keys, values, mask)

        # Combine the heads back together
        out = self.combine_heads(attention)

        # Pass through a final linear layer
        out = self.fc_out(out)
        return out


'''
The below class implements a simple Feed Forward Neural Network.
This is implemented from Week 8, Slide 50 of the course.
'''
class FeedForward(nn.Module):
    def __init__(self, embed_size, hidden_size):
        super(FeedForward, self).__init__()
        self.fc1 = nn.Linear(embed_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, embed_size)

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = self.fc2(x)
        return x


'''
The below class implements a single layer of the Transformer model.
The below architecture is from the diagram in Week 8, Slide 51 of the course.
'''
class Transformer(nn.Module):
    def __init__(self, embed_size, num_heads, ff_hidden_dim):
        super(Transformer, self).__init__()
        self.multi_head_attention = MultiHeadAttention(embed_size, num_heads)
        self.feed_forward = FeedForward(embed_size, ff_hidden_dim)
        self.norm1 = nn.LayerNorm(embed_size)
        self.norm2 = nn.LayerNorm(embed_size)

    def forward(self, x, mask=None):
        attention = self.multi_head_attention(x, x, x, mask)
        x = self.norm1(attention + x)
        ff_output = self.feed_forward(x)
        x = self.norm2(ff_output + x)
        return x


'''
The below class implements a Transformer-based language model for tweets.
It uses the Transformer architecture to predict the next token in a sequence of tokens (tweets).

Below model puts together the Positional Encoding, Multi-Head Attention and Transformer layers 
to create a complete language model.
'''
class TweetLanguageModel(nn.Module):
    def __init__(self, vocab_size, embed_size, num_heads, ff_hidden_dim, num_layers, max_len=320):
        super(TweetLanguageModel, self).__init__()
        self.embedding = nn.Embedding(vocab_size, embed_size)
        self.pos_encoding = PositionalEncoding(embed_size, max_len)

        # Multiple layers of the transformer
        self.layers = nn.ModuleList([
            Transformer(embed_size, num_heads, ff_hidden_dim)
            for _ in range(num_layers)
        ])

        self.fc_out = nn.Linear(embed_size, vocab_size)

    def create_mask(self, seq_length):
        # This creates a lower triangluar matrix with 1s so that future positions are not seen by the model.
        # We do unsqueeze to match the dimensions of x
        return torch.tril(torch.ones((seq_length, seq_length), device=device)).unsqueeze(0).unsqueeze(0)

    def forward(self, x):
        mask = self.create_mask(x.size(1))
        x = self.pos_encoding(self.embedding(x))
        for layer in self.layers:
            x = layer(x, mask=mask)
        logits = self.fc_out(x)
        return logits