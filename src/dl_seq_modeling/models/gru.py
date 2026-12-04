import torch
import torch.nn as nn


class GRULanguageModel(nn.Module):

    def __init__(self, vocab_size, embed_size, hidden_size,
                 num_layers, dropout=0.0):

        super(GRULanguageModel, self).__init__()

        # Embedding layer
        self.embedding = nn.Embedding(vocab_size, embed_size)

        # Stacked GRU layers
        self.gru = nn.GRU(
            input_size=embed_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            bias=True,
            batch_first=True,
            dropout=dropout,
            bidirectional=False
        )

        # Linear output layer
        self.fc_out = nn.Linear(hidden_size, vocab_size)

    def forward(self, x):

        # Pass input through embedding
        x = self.embedding(x)

        # Pass embedding through GRU
        output, h = self.gru(x)

        # Pass GRU output through linear layer
        logits = self.fc_out(output)

        return logits