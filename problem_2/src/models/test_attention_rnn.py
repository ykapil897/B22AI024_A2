"""
Simple test to verify Attention RNN functionality.
"""

import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import torch

from dataset.vocabulary import Vocabulary
from models.attention_rnn_model import AttentionRNN


def main():

    vocab = Vocabulary()

    model = AttentionRNN(
        vocab_size=vocab.size,
        embedding_dim=32,
        hidden_size=128
    )

    print("Attention RNN created")

    print("Trainable parameters:", model.count_parameters())

    sample_input = torch.randint(0, vocab.size, (1, 6))

    output, hidden = model(sample_input)

    print("Output shape:", output.shape)


if __name__ == "__main__":
    main()