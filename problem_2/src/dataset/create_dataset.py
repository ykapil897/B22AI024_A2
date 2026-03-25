"""
create_dataset.py

Purpose
-------
This script prepares the dataset used for training the
character-level name generation models.

Steps performed:
    1. Read a raw list of Indian names
    2. Clean the dataset (remove duplicates, trim spaces)
    3. Ensure all names are alphabetic
    4. Select exactly 1000 unique names
    5. Save them into TrainingNames.txt

The script is intentionally written in a simple way so that
each step is easy to understand and modify.
"""


RAW_NAMES_FILE = "data/raw_names.txt"
OUTPUT_FILE = "data/TrainingNames.txt"


def clean_name(name: str):
    """
    Cleans individual names.

    - removes spaces
    - removes newline characters
    - converts to lowercase
    """

    name = name.strip()
    name = name.lower()

    return name


def is_valid_name(name: str):
    """
    Checks whether the name is valid.

    A valid name should:
        - contain only alphabet characters
        - have reasonable length (>=3)
    """

    if len(name) < 3:
        return False

    if not name.isalpha():
        return False

    return True


def load_raw_names():
    """
    Loads raw names from the input file.
    Splits names by spaces or newline characters.
    """

    with open(RAW_NAMES_FILE, "r") as f:
        text = f.read()

    names = text.split()   # splits on space, newline, tab automatically

    return names

def prepare_dataset():
    """
    Main dataset preparation function.
    """

    raw_names = load_raw_names()

    cleaned_names = []

    for name in raw_names:

        name = clean_name(name)

        if is_valid_name(name):
            cleaned_names.append(name)

    # Remove duplicates
    unique_names = list(set(cleaned_names))

    # Sort alphabetically (helps reproducibility)
    unique_names.sort()

    # Ensure we only keep 1000 names
    final_names = unique_names[:1000]

    print("Total raw names:", len(raw_names))
    print("After cleaning:", len(unique_names))
    print("Final dataset size:", len(final_names))

    save_dataset(final_names)


def save_dataset(names):
    """
    Saves the final names into TrainingNames.txt
    """

    with open(OUTPUT_FILE, "w") as f:

        for name in names:
            f.write(name + "\n")

    print("Dataset saved to:", OUTPUT_FILE)


if __name__ == "__main__":
    prepare_dataset()