"""
name_dataset.py

Dataset class used to load the names and convert them
into training sequences for the neural network.

For each name we create two sequences:

Example:
    name = "aarav"

Processed sequence:
    "^aarav$"

Input sequence:
    "^ a a r a v"

Target sequence:
    "a a r a v $"

The model learns to predict the next character in the sequence.
"""

import torch
from torch.utils.data import Dataset

from dataset.vocabulary import Vocabulary


class NameDataset(Dataset):

    def __init__(self, file_path):

        self.vocab = Vocabulary()

        # Load names from dataset file
        with open(file_path, "r") as f:
            self.names = [line.strip() for line in f.readlines()]

        # Convert names into processed sequences
        self.data = self.prepare_sequences(self.names)

    def prepare_sequences(self, names):
        """
        Converts names into encoded sequences with start and end tokens.
        """

        sequences = []

        for name in names:

            # Add start and end tokens
            sequence = "^" + name + "$"

            # Convert characters to indices
            encoded = self.vocab.encode(sequence)

            sequences.append(encoded)

        return sequences

    def __len__(self):
        """
        Returns number of samples in dataset.
        """

        return len(self.data)

    def __getitem__(self, idx):
        """
        Returns input and target tensors for a given index.
        """

        sequence = self.data[idx]

        # Input sequence removes last character
        input_seq = sequence[:-1]

        # Target sequence removes first character
        target_seq = sequence[1:]

        input_tensor = torch.tensor(input_seq, dtype=torch.long)
        target_tensor = torch.tensor(target_seq, dtype=torch.long)

        return input_tensor, target_tensor