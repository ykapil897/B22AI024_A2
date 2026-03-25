"""
test_blstm.py

Quick script to verify that the BLSTM model runs correctly.
"""

import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import torch

from dataset.vocabulary import Vocabulary
from models.blstm_model import BLSTMModel


def main():

    vocab = Vocabulary()
    vocab_size = vocab.size

    model = BLSTMModel(
        vocab_size=vocab_size,
        embedding_dim=32,
        hidden_size=128
    )

    print("BLSTM model initialized")

    print("Trainable parameters:", model.count_parameters())

    # Dummy input batch
    sample_input = torch.randint(0, vocab_size, (1, 6))

    output, hidden = model(sample_input)

    print("Output shape:", output.shape)


if __name__ == "__main__":
    main()