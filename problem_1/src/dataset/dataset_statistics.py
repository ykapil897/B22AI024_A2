"""
Script: dataset_statistics.py

Purpose:
This script computes basic statistics of the training corpus
that was generated during the preprocessing stage.

These statistics help us understand the size and characteristics
of the dataset before training Word2Vec models.

Metrics computed:
1. Number of documents
2. Total number of tokens
3. Vocabulary size (unique words)
4. Most frequent words

The results are saved to a text file so they can be included
directly in the assignment report.

Author: Kapil
"""

import pickle
from collections import Counter
from pathlib import Path


# ------------------------------------------------------------
# Step 1: Define file paths
# ------------------------------------------------------------

TOKEN_FILE = Path("data/cleaned/corpus_tokens.pkl")
OUTPUT_FILE = Path("results/dataset_statistics.txt")

OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)


# ------------------------------------------------------------
# Step 2: Load tokenized corpus
# ------------------------------------------------------------

def load_tokens():
    """
    Load the tokenized corpus created during preprocessing.

    The file contains a list of documents where each document
    is represented as a list of tokens.
    """

    with open(TOKEN_FILE, "rb") as f:
        tokens = pickle.load(f)

    return tokens


# ------------------------------------------------------------
# Step 3: Compute statistics
# ------------------------------------------------------------

def compute_statistics(tokenized_docs):

    # number of documents
    num_documents = len(tokenized_docs)

    # flatten all tokens
    all_tokens = []

    for doc in tokenized_docs:
        all_tokens.extend(doc)

    # total tokens
    total_tokens = len(all_tokens)

    # vocabulary (unique words)
    vocabulary = set(all_tokens)
    vocab_size = len(vocabulary)

    # frequency distribution
    word_freq = Counter(all_tokens)

    # top frequent words
    top_words = word_freq.most_common(20)

    return num_documents, total_tokens, vocab_size, top_words


# ------------------------------------------------------------
# Step 4: Save statistics
# ------------------------------------------------------------

def save_statistics(num_docs, total_tokens, vocab_size, top_words):

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:

        f.write("Dataset Statistics\n")
        f.write("-------------------\n")

        f.write(f"Total documents: {num_docs}\n")
        f.write(f"Total tokens: {total_tokens}\n")
        f.write(f"Vocabulary size: {vocab_size}\n\n")

        f.write("Top 20 most frequent words:\n")

        for word, freq in top_words:
            f.write(f"{word} : {freq}\n")

    print("Dataset statistics saved to:", OUTPUT_FILE)


# ------------------------------------------------------------
# Step 5: Run the pipeline
# ------------------------------------------------------------

if __name__ == "__main__":

    # load tokenized corpus
    tokenized_docs = load_tokens()

    # compute statistics
    num_docs, total_tokens, vocab_size, top_words = compute_statistics(tokenized_docs)

    # save results
    save_statistics(num_docs, total_tokens, vocab_size, top_words)