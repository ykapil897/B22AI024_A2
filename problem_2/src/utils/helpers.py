"""
helpers.py

Utility helper functions used across the project.

These utilities are intentionally kept simple and readable
so that they can be reused by training scripts and evaluation scripts.

Functions included:
    - set_seed(): for reproducibility
    - get_device(): detect CPU / GPU
    - save_model(): store trained model
    - load_model(): load trained model
"""

import torch
import random
import numpy as np


def set_seed(seed_value: int = 42):
    """
    Sets random seeds for reproducibility.

    Neural networks involve randomness in:
        - weight initialization
        - data shuffling
        - dropout layers

    Setting the same seed ensures that results
    are consistent across multiple runs.
    """

    random.seed(seed_value)
    np.random.seed(seed_value)
    torch.manual_seed(seed_value)

    # If CUDA is available we also fix CUDA randomness
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed_value)


def get_device():
    """
    Detects whether GPU is available.

    If CUDA GPU exists we use it because training becomes faster.
    Otherwise the model will run on CPU.
    """

    if torch.cuda.is_available():
        device = torch.device("cuda")
        print("Using GPU for training")
    else:
        device = torch.device("cpu")
        print("Using CPU for training")

    return device


def save_model(model, path):
    """
    Saves the model parameters to disk.

    Only the state_dict is saved because
    it is lighter and recommended by PyTorch.
    """

    torch.save(model.state_dict(), path)
    print(f"Model saved to {path}")


def load_model(model, path, device):
    """
    Loads saved model parameters.

    Args:
        model: model architecture object
        path: location of saved weights
        device: cpu or cuda
    """

    model.load_state_dict(torch.load(path, map_location=device))
    model.to(device)

    print(f"Model loaded from {path}")

    return model