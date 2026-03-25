"""
test_dataset.py

This script verifies that the dataset loader works correctly.
"""

from dataset.name_dataset import NameDataset


DATA_PATH = "../../data/TrainingNames.txt"


def main():

    dataset = NameDataset(DATA_PATH)

    print("Dataset size:", len(dataset))

    # Inspect one sample
    input_tensor, target_tensor = dataset[0]

    print("Input tensor :", input_tensor)
    print("Target tensor:", target_tensor)


if __name__ == "__main__":
    main()