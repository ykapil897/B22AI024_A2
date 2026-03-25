"""
rnn_model.py

This file implements a basic character-level Recurrent Neural Network (RNN)
for name generation.

The model receives a sequence of characters and learns to predict
the next character at every step.

Example:

Input sequence  : ^ a a r a v
Target sequence : a a r a v $

During training, the model learns patterns in character sequences
so that it can later generate new names one character at a time.
"""

import torch
import torch.nn as nn


class VanillaRNN(nn.Module):

    def __init__(self, vocab_size, embedding_dim, hidden_size):
        """
        Initializes the model architecture.

        Args:
            vocab_size   : number of characters in vocabulary
            embedding_dim: size of character embeddings
            hidden_size  : number of hidden units in the RNN
        """

        super(VanillaRNN, self).__init__()

        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        self.hidden_size = hidden_size

        # ----------------------------------------------------------
        # Embedding Layer
        # ----------------------------------------------------------
        # Characters are initially represented as integer indices.
        # Neural networks work better with dense vector representations,
        # therefore we map each character index to a learned vector.
        #
        # Example:
        #    'a' → [0.2, -0.4, 0.8, ...]
        #
        # This allows the model to learn relationships between characters.
        # ----------------------------------------------------------

        self.embedding = nn.Embedding(vocab_size, embedding_dim)

        # ----------------------------------------------------------
        # RNN Layer
        # ----------------------------------------------------------
        # The RNN processes the sequence one character at a time.
        #
        # At each time step it updates a hidden state:
        #
        #   h_t = tanh(Wx * x_t + Wh * h_{t-1})
        #
        # The hidden state acts as a memory that summarizes
        # all characters seen so far in the sequence.
        #
        # This is what allows the model to learn patterns
        # like common prefixes and suffixes in names.
        # ----------------------------------------------------------

        self.rnn = nn.RNN(
            input_size=embedding_dim,
            hidden_size=hidden_size,
            batch_first=True
        )

        # ----------------------------------------------------------
        # Output Layer
        # ----------------------------------------------------------
        # After computing the hidden state, we map it to a vector
        # whose dimension equals the vocabulary size.
        #
        # Each value represents the score for a possible next character.
        # ----------------------------------------------------------

        self.fc = nn.Linear(hidden_size, vocab_size)

    def forward(self, x, hidden=None):
        """
        Forward pass of the RNN.

        Args:
            x      : input tensor of shape (batch_size, seq_len)
            hidden : previous hidden state

        Returns:
            logits : predicted character scores
            hidden : updated hidden state
        """

        # Convert character indices into embeddings
        embedded = self.embedding(x)

        # Run the sequence through the RNN
        output, hidden = self.rnn(embedded, hidden)

        # Map hidden states to vocabulary scores
        logits = self.fc(output)

        return logits, hidden

    def init_hidden(self, batch_size, device):
        """
        Initializes the hidden state.

        At the start of every sequence we begin with
        a zero hidden state.

        Shape required by PyTorch RNN:
            (num_layers, batch_size, hidden_size)
        """

        return torch.zeros(1, batch_size, self.hidden_size).to(device)

    def count_parameters(self):
        """
        Utility function to count the number of trainable parameters.

        This value must be reported in the assignment report.
        """

        return sum(p.numel() for p in self.parameters() if p.requires_grad)