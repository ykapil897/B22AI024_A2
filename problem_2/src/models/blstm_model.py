"""
blstm_model.py

This file implements a Bidirectional LSTM model for character-level
name generation.

Unlike a standard RNN that reads the sequence only from left to right,
a Bidirectional LSTM reads the sequence in two directions:

    1) Forward  : beginning → end
    2) Backward : end → beginning

The hidden states from both directions are concatenated together.
This helps the model understand both prefix and suffix patterns.

Example:
    Name: krishna

Forward context helps learn:
    k → r → i → s → h

Backward context helps learn:
    a ← n ← h ← s ← i

Combining both improves the representation of each character.
"""

import torch
import torch.nn as nn


class BLSTMModel(nn.Module):

    def __init__(self, vocab_size, embedding_dim, hidden_size):
        """
        Initializes the Bidirectional LSTM model.

        Args:
            vocab_size   : total number of characters
            embedding_dim: size of character embedding vectors
            hidden_size  : hidden dimension of LSTM
        """

        super(BLSTMModel, self).__init__()

        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        self.hidden_size = hidden_size

        # ---------------------------------------------------------
        # Embedding Layer
        # ---------------------------------------------------------
        # Similar to the RNN model, the embedding layer converts
        # character indices into dense vectors.
        #
        # Instead of working with raw integer values, the network
        # learns a continuous representation for each character.
        #
        # This helps capture similarities between characters
        # during training.
        # ---------------------------------------------------------

        self.embedding = nn.Embedding(vocab_size, embedding_dim)

        # ---------------------------------------------------------
        # Bidirectional LSTM
        # ---------------------------------------------------------
        # A standard RNN processes sequences only in the forward
        # direction. This means the prediction at a position depends
        # only on previous characters.
        #
        # A Bidirectional LSTM processes the sequence twice:
        #
        # Forward pass  : left → right
        # Backward pass : right → left
        #
        # The outputs from both directions are concatenated.
        #
        # This allows the network to capture patterns involving
        # both prefixes and suffixes of names.
        # ---------------------------------------------------------

        self.lstm = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_size,
            batch_first=True,
            bidirectional=True
        )

        # ---------------------------------------------------------
        # Output Layer
        # ---------------------------------------------------------
        # Since the LSTM is bidirectional, the output size becomes:
        #
        #     hidden_size * 2
        #
        # because forward and backward states are concatenated.
        #
        # The linear layer maps this representation into
        # vocabulary-sized scores for predicting the next character.
        # ---------------------------------------------------------

        self.fc = nn.Linear(hidden_size * 2, vocab_size)

    def forward(self, x, hidden=None):
        """
        Forward pass of the BLSTM.

        Args:
            x      : input tensor (batch_size, seq_len)
            hidden : previous hidden state (optional)

        Returns:
            logits : predicted character scores
            hidden : updated hidden state
        """

        # Convert character indices to embeddings
        embedded = self.embedding(x)

        # Pass sequence through bidirectional LSTM
        output, hidden = self.lstm(embedded, hidden)

        # Convert hidden states to vocabulary logits
        logits = self.fc(output)

        return logits, hidden

    def init_hidden(self, batch_size, device):
        """
        Initializes hidden and cell states for LSTM.

        LSTM requires two states:
            hidden state (h)
            cell state (c)

        For bidirectional LSTM we need states for
        both forward and backward directions.

        Shape:
            (num_layers * num_directions, batch_size, hidden_size)
        """

        num_directions = 2

        h0 = torch.zeros(num_directions, batch_size, self.hidden_size).to(device)
        c0 = torch.zeros(num_directions, batch_size, self.hidden_size).to(device)

        return (h0, c0)

    def count_parameters(self):
        """
        Counts total trainable parameters in the model.

        This value will be reported in the assignment report.
        """

        return sum(p.numel() for p in self.parameters() if p.requires_grad)