import torch
import torch.nn as nn

class LSTMLanguageModel(nn.Module):
    
    def __init__(self, vocab_size, embed_size, hidden_size, num_layers, dropout=0.0):
        
        super(LSTMLanguageModel, self).__init__()
        
        #embedding layer
        self.embedding = nn.Embedding(vocab_size, embed_size)
        
        #stacked LSTM layer
        self.lstm = nn.LSTM(
            input_size=embed_size, 
            hidden_size=hidden_size, 
            num_layers=num_layers, 
            bias=True,
            batch_first=True, 
            dropout=dropout,
            bidirectional=False
        )
        
        #Linier output layer
        self.fc_out = nn.Linear(hidden_size, vocab_size)
        
        
    def forward(self, x):
        # pass input through embedding
        x = self.embedding(x)
        
        #pass embedding through LSTM
        output, (h, c) = self.lstm(x)
        
        #Pass LSTM output through linear layer
        logits = self.fc_out(output)
        
        # Return logits
        return logits