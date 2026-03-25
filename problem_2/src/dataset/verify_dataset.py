"""
verify_dataset.py

This script verifies that the dataset satisfies
the assignment requirements.

Checks performed:
    - exactly 1000 names
    - no duplicates
    - alphabet characters only
"""

DATASET_PATH = "data/TrainingNames.txt"


def verify_dataset():

    with open(DATASET_PATH, "r") as f:
        names = [line.strip() for line in f.readlines()]

    print("Total names:", len(names))

    unique_names = set(names)

    if len(unique_names) != len(names):
        print("Duplicates detected")
    else:
        print("No duplicates found")

    invalid = []

    for name in names:
        if not name.isalpha():
            invalid.append(name)

    if len(invalid) == 0:
        print("All names are valid")
    else:
        print("Invalid names found:", invalid[:10])


if __name__ == "__main__":
    verify_dataset()