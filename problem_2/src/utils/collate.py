"""
collate.py

Custom collate function for DataLoader.

Since names have different lengths, we need to pad them
so they can be stacked into a batch tensor.
"""

from torch.nn.utils.rnn import pad_sequence


def name_collate_fn(batch):
    """
    Pads sequences within a batch.

    batch contains:
        [(input_tensor, target_tensor), ...]
    """

    inputs = [item[0] for item in batch]
    targets = [item[1] for item in batch]

    # Pad sequences to the same length
    inputs_padded = pad_sequence(inputs, batch_first=True, padding_value=0)
    targets_padded = pad_sequence(targets, batch_first=True, padding_value=0)

    return inputs_padded, targets_padded