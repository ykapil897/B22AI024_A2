"""
attention_rnn_model.py

This file implements a character-level RNN with a simple attention mechanism.

In a standard RNN, the prediction at time step t depends mainly on the
current hidden state h_t. However, that hidden state compresses all
previous information into a single vector, which may cause information
loss for longer sequences.

Attention improves this by allowing the model to "look back" at
previous hidden states and decide which ones are important for
predicting the next character.

The model computes attention weights over all previous hidden states,
then creates a context vector which summarizes the relevant information.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class AttentionRNN(nn.Module):

    def __init__(self, vocab_size, embedding_dim, hidden_size):
        """
        Initializes the Attention-based RNN.

        Args:
            vocab_size   : number of characters in vocabulary
            embedding_dim: embedding vector size
            hidden_size  : RNN hidden dimension
        """

        super(AttentionRNN, self).__init__()

        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        self.hidden_size = hidden_size

        # -------------------------------------------------------
        # Embedding Layer
        # -------------------------------------------------------
        # Converts character indices into dense vectors.
        # This helps the model learn relationships between characters.
        # -------------------------------------------------------

        self.embedding = nn.Embedding(vocab_size, embedding_dim)

        # -------------------------------------------------------
        # RNN Layer
        # -------------------------------------------------------
        # Processes characters sequentially and produces hidden states.
        # Each hidden state summarizes information up to that point.
        # -------------------------------------------------------

        self.rnn = nn.RNN(
            input_size=embedding_dim,
            hidden_size=hidden_size,
            batch_first=True
        )

        # -------------------------------------------------------
        # Attention Scoring Layer
        # -------------------------------------------------------
        # This layer computes similarity scores between
        # the current hidden state and all previous hidden states.
        # -------------------------------------------------------

        self.attention = nn.Linear(hidden_size, hidden_size)

        # -------------------------------------------------------
        # Output Layer
        # -------------------------------------------------------
        # The context vector and current hidden state are concatenated.
        # The combined representation is used to predict the next character.
        # -------------------------------------------------------

        self.fc = nn.Linear(hidden_size * 2, vocab_size)

    def compute_attention(self, hidden_states, current_hidden):
        """
        Computes attention weights.

        Args:
            hidden_states : all hidden states from the sequence
            current_hidden: hidden state at current time step

        Returns:
            context vector and attention weights
        """

        # -------------------------------------------------------
        # Attention Score Calculation
        # -------------------------------------------------------
        # We compute similarity between current hidden state
        # and each previous hidden state.
        #
        # This tells the model which previous characters
        # are important for the current prediction.
        # -------------------------------------------------------

        scores = torch.bmm(
            hidden_states,
            current_hidden.unsqueeze(2)
        ).squeeze(2)

        # Convert scores into probabilities
        attention_weights = F.softmax(scores, dim=1)

        # -------------------------------------------------------
        # Context Vector
        # -------------------------------------------------------
        # The context vector is a weighted sum of previous
        # hidden states using the attention weights.
        #
        # This vector represents the important parts of the
        # sequence needed for prediction.
        # -------------------------------------------------------

        context = torch.bmm(
            attention_weights.unsqueeze(1),
            hidden_states
        ).squeeze(1)

        return context, attention_weights

    def forward(self, x, hidden=None):
        """
        Forward pass of the Attention RNN.

        Args:
            x      : input tensor (batch_size, seq_len)
            hidden : previous hidden state

        Returns:
            logits : predicted scores for next characters
            hidden : updated hidden state
        """

        embedded = self.embedding(x)

        # Run through RNN
        outputs, hidden = self.rnn(embedded, hidden)

        batch_size, seq_len, _ = outputs.size()

        logits_list = []

        # -------------------------------------------------------
        # Apply attention at each time step
        # -------------------------------------------------------

        for t in range(seq_len):

            current_hidden = outputs[:, t, :]

            context, _ = self.compute_attention(outputs, current_hidden)

            combined = torch.cat((current_hidden, context), dim=1)

            logits = self.fc(combined)

            logits_list.append(logits.unsqueeze(1))

        logits = torch.cat(logits_list, dim=1)

        return logits, hidden

    def init_hidden(self, batch_size, device):
        """
        Initializes the hidden state of the RNN.
        """

        return torch.zeros(1, batch_size, self.hidden_size).to(device)

    def count_parameters(self):
        """
        Counts total trainable parameters in the model.
        """

        return sum(p.numel() for p in self.parameters() if p.requires_grad)