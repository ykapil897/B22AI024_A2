"""
Simple test script to verify that the RNN model runs correctly.
"""

import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import torch

from dataset.vocabulary import Vocabulary
from models.rnn_model import VanillaRNN


def main():

    vocab = Vocabulary()

    vocab_size = vocab.size

    model = VanillaRNN(
        vocab_size=vocab_size,
        embedding_dim=32,
        hidden_size=128
    )

    print("Model created successfully")

    print("Trainable parameters:", model.count_parameters())

    # Fake batch example
    sample_input = torch.randint(0, vocab_size, (1, 6))

    output, hidden = model(sample_input)

    print("Output shape:", output.shape)


if __name__ == "__main__":
    main()