"""
vocabulary.py

This file defines the character vocabulary used by the model.

Since this is a character-level language model, each character
is treated as a token.

Vocabulary includes:
    - start token '^'
    - end token '$'
    - lowercase alphabet characters

Example vocabulary:

['^', '$', 'a', 'b', 'c', ..., 'z']

This file also provides helper functions to convert between
characters and numerical indices which are required by neural networks.
"""

import string


class Vocabulary:
    def __init__(self):

        # Special tokens
        self.start_token = "^"
        self.end_token = "$"

        # All lowercase alphabets
        letters = list(string.ascii_lowercase)

        # Final vocabulary
        self.chars = [self.start_token, self.end_token] + letters

        # Vocabulary size
        self.size = len(self.chars)

        # Character → index mapping
        self.char_to_idx = {ch: idx for idx, ch in enumerate(self.chars)}

        # Index → character mapping
        self.idx_to_char = {idx: ch for idx, ch in enumerate(self.chars)}

    def encode(self, text):
        """
        Converts a string into a list of character indices.

        Example:
            "aarav" → [2,2,19,2,23]
        """

        return [self.char_to_idx[c] for c in text]

    def decode(self, indices):
        """
        Converts list of indices back to characters.

        Example:
            [2,2,19,2,23] → "aarav"
        """

        chars = [self.idx_to_char[i] for i in indices]

        return "".join(chars)