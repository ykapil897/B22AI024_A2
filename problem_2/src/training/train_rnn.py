"""
train_rnn.py

Training script for the Vanilla RNN model.

The model learns to predict the next character in a sequence.

Example training pair:

Input  : ^ a a r a v
Target : a a r a v $

The loss is computed for every position in the sequence.
"""

import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from dataset.name_dataset import NameDataset
from dataset.vocabulary import Vocabulary
from models.rnn_model import VanillaRNN
from src.utils.helpers import get_device, set_seed, save_model
from src.utils.collate import name_collate_fn


DATA_PATH = "data/TrainingNames.txt"


def train():

    set_seed(42)
    device = get_device()

    vocab = Vocabulary()

    dataset = NameDataset(DATA_PATH)

    loader = DataLoader(
        dataset,
        batch_size=32,
        shuffle=True,
        collate_fn=name_collate_fn
    )

    model = VanillaRNN(
        vocab_size=vocab.size,
        embedding_dim=32,
        hidden_size=128
    ).to(device)

    print("Trainable parameters:", model.count_parameters())

    optimizer = torch.optim.Adam(model.parameters(), lr=0.003)

    criterion = nn.CrossEntropyLoss()

    epochs = 30

    for epoch in range(epochs):

        total_loss = 0

        for input_seq, target_seq in loader:

            input_seq = input_seq.to(device)
            target_seq = target_seq.to(device)

            batch_size = input_seq.size(0)

            hidden = model.init_hidden(batch_size, device)

            optimizer.zero_grad()

            """
            Forward pass

            The model processes the full character sequence and
            predicts the next character at each time step.
            """

            outputs, hidden = model(input_seq, hidden)

            """
            Reshape tensors for loss computation.

            CrossEntropyLoss expects:

                (batch_size * seq_len, vocab_size)
            """

            outputs = outputs.reshape(-1, vocab.size)
            targets = target_seq.reshape(-1)

            loss = criterion(outputs, targets)

            """
            Backpropagation

            The gradients of the loss with respect to all
            model parameters are computed.
            """

            loss.backward()

            """
            Optimizer step

            Parameters are updated using the Adam optimizer.
            Adam adapts learning rates automatically for each parameter.
            """

            optimizer.step()

            total_loss += loss.item()

        avg_loss = total_loss / len(loader)

        print(f"Epoch {epoch+1}/{epochs}  Loss: {avg_loss:.4f}")

    save_model(model, "results/rnn_model.pt")


if __name__ == "__main__":
    train()