"""
generate_names.py

This script loads trained models and generates new names.

The generation process is autoregressive:
    - start with the start token '^'
    - predict the next character
    - feed prediction back into the model
    - repeat until the end token '$' appears

Each model generates 1000 names which are stored in
the results directory.
"""

import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import torch

from dataset.vocabulary import Vocabulary
from models.rnn_model import VanillaRNN
from models.blstm_model import BLSTMModel
from models.attention_rnn_model import AttentionRNN
from src.utils.helpers import load_model, get_device


RESULTS_DIR = "results/"


def generate_name(model, vocab, device, max_length=20):
    """
    Generates a single name from the model.

    Args:
        model      : trained model
        vocab      : vocabulary object
        device     : cpu or gpu
        max_length : safety limit to avoid infinite loops
    """

    model.eval()

    # Start token
    start_idx = vocab.char_to_idx["^"]
    end_idx = vocab.char_to_idx["$"]

    input_char = torch.tensor([[start_idx]], device=device)

    hidden = model.init_hidden(1, device)

    generated_indices = []

    for _ in range(max_length):

        outputs, hidden = model(input_char, hidden)

        logits = outputs[:, -1, :]

        # Convert logits to probabilities
        probs = torch.softmax(logits, dim=1)

        # Sample next character
        next_idx = torch.multinomial(probs, 1).item()

        if next_idx == end_idx:
            break

        generated_indices.append(next_idx)

        # Feed prediction back into model
        input_char = torch.tensor([[next_idx]], device=device)

    name = vocab.decode(generated_indices)

    return name


def generate_names(model, vocab, device, num_names=1000):
    """
    Generates multiple names.
    """

    names = []

    for _ in range(num_names):

        name = generate_name(model, vocab, device)

        if len(name) > 1:
            names.append(name)

    return names


def save_names(names, path):
    """
    Saves generated names to file.
    """

    with open(path, "w") as f:

        for name in names:
            f.write(name + "\n")

    print("Saved:", path)


def main():

    device = get_device()

    vocab = Vocabulary()

    vocab_size = vocab.size

    # -----------------------------
    # Load trained models
    # -----------------------------

    rnn = VanillaRNN(vocab_size, 32, 128)
    rnn = load_model(rnn, RESULTS_DIR + "rnn_model.pt", device)

    blstm = BLSTMModel(vocab_size, 32, 128)
    blstm = load_model(blstm, RESULTS_DIR + "blstm_model.pt", device)

    attention = AttentionRNN(vocab_size, 32, 128)
    attention = load_model(attention, RESULTS_DIR + "attention_model.pt", device)

    # -----------------------------
    # Generate names
    # -----------------------------

    print("Generating RNN names...")
    rnn_names = generate_names(rnn, vocab, device)

    print("Generating BLSTM names...")
    blstm_names = generate_names(blstm, vocab, device)

    print("Generating Attention names...")
    attention_names = generate_names(attention, vocab, device)

    # -----------------------------
    # Save results
    # -----------------------------

    save_names(rnn_names, RESULTS_DIR + "rnn_names.txt")
    save_names(blstm_names, RESULTS_DIR + "blstm_names.txt")
    save_names(attention_names, RESULTS_DIR + "attention_names.txt")


if __name__ == "__main__":
    main()