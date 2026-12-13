import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence

class Encoder(nn.Module):
    def __init__(self, vocab_size, embedding_dim, hidden_size):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx = 0)
        self.gru = nn.GRU(
            input_size = embedding_dim,
            hidden_size = hidden_size,
            batch_first = True
            )

    def forward(self, encoder_input_ids):
        lengths = (encoder_input_ids != 0).sum(dim = 1)
        embedded = self.embedding(encoder_input_ids)
        packed = pack_padded_sequence(
            input = embedded,
            lengths = lengths.cpu(),
            batch_first = True,
            enforce_sorted = False
        )
        output, hidden = self.gru(packed)
        return hidden

class Decoder(nn.Module):
    def __init__(self, vocab_size, embedding_dim, hidden_size):
        super().__init__()

        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx = 0)
        self.gru = nn.GRU(
            input_size = embedding_dim,
            hidden_size = hidden_size,
            batch_first = True
            )
        self.fc = nn.Linear(hidden_size, vocab_size)

    def forward(self, decoder_input_ids, hidden):
        embedded = self.embedding(decoder_input_ids)
        output, hidden = self.gru(embedded, hidden)
        logits = self.fc(output)
        return logits, hidden

class Seq2Seq(nn.Module):
    def __init__(self, encoder, decoder):
        super().__init__()

        self.encoder = encoder
        self.decoder = decoder

    def forward(self, encoder_input_ids, decoder_input_ids):
        hidden = self.encoder(encoder_input_ids)
        logits, hidden = self.decoder(decoder_input_ids, hidden)
        return logits
    