"""
Script: clean_text.py

Purpose:
This script reads the raw text extracted from the IIT Jodhpur
PDF documents and performs basic cleaning operations.

The cleaning stage prepares the text for tokenization by
removing unwanted symbols, numbers and formatting artifacts
that often appear during PDF text extraction.

Cleaning operations performed:
1. Convert text to lowercase
2. Remove punctuation marks
3. Remove numbers
4. Remove extra spaces

The cleaned text is stored so that it can later be tokenized
for Word2Vec training.

Author: Kapil
"""

import re
from pathlib import Path


# -----------------------------------------------------------
# Step 1: define input/output directories
# -----------------------------------------------------------

INPUT_DIR = Path("data/extracted")
OUTPUT_DIR = Path("data/cleaned")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# -----------------------------------------------------------
# Step 2: text cleaning function
# -----------------------------------------------------------

def clean_text(text):

    # Convert text to lowercase so that words like
    # "Research" and "research" are treated as the same word.
    text = text.lower()

    # Remove numbers because they do not contribute much
    # to semantic word relationships for this assignment.
    text = re.sub(r"\d+", " ", text)

    # Remove punctuation symbols that appear in PDF formatting
    text = re.sub(r"[^\w\s]", " ", text)

    # Remove multiple spaces created during cleaning
    text = re.sub(r"\s+", " ", text)

    return text


# -----------------------------------------------------------
# Step 3: process all extracted text files
# -----------------------------------------------------------

def process_files():

    cleaned_documents = []

    for file in INPUT_DIR.glob("*.txt"):

        print(f"Cleaning file: {file.name}")

        text = open(file, encoding="utf-8").read()

        cleaned = clean_text(text)

        cleaned_documents.append(cleaned)

    return cleaned_documents


# -----------------------------------------------------------
# Step 4: save cleaned corpus
# -----------------------------------------------------------

def save_cleaned_corpus(cleaned_documents):

    corpus_file = OUTPUT_DIR / "corpus.txt"

    with open(corpus_file, "w", encoding="utf-8") as f:

        for doc in cleaned_documents:
            f.write(doc + "\n")

    print("Cleaned corpus saved to:", corpus_file)


# -----------------------------------------------------------
# Step 5: run script
# -----------------------------------------------------------

if __name__ == "__main__":

    cleaned_documents = process_files()

    save_cleaned_corpus(cleaned_documents)