"""
Script: tokenize_corpus.py

Purpose:
This script converts the cleaned corpus into tokens.

Tokenization means splitting the text into individual
words so that Word2Vec can learn relationships between
words based on their context.

Each document will be converted into a list of tokens.

The resulting tokenized corpus will be saved using pickle
so that it can be easily loaded during Word2Vec training.

Author: Kapil
"""

import nltk
import pickle
from pathlib import Path
from nltk.tokenize import word_tokenize

# download tokenizer if not installed
nltk.download("punkt")
nltk.download('punkt_tab')


# -----------------------------------------------------------
# Step 1: define paths
# -----------------------------------------------------------

CLEANED_CORPUS = Path("data/cleaned/corpus.txt")
OUTPUT_FILE = Path("data/cleaned/corpus_tokens.pkl")


# -----------------------------------------------------------
# Step 2: read cleaned corpus
# -----------------------------------------------------------

def load_corpus():

    with open(CLEANED_CORPUS, encoding="utf-8") as f:
        lines = f.readlines()

    return lines


# -----------------------------------------------------------
# Step 3: tokenize text
# -----------------------------------------------------------

def tokenize_documents(lines):

    tokenized_documents = []

    for line in lines:

        # Tokenization splits a sentence into words.
        tokens = word_tokenize(line)

        # Remove very short tokens that are likely noise
        tokens = [w for w in tokens if len(w) > 2]

        tokenized_documents.append(tokens)

    return tokenized_documents


# -----------------------------------------------------------
# Step 4: save tokens
# -----------------------------------------------------------

def save_tokens(tokens):

    with open(OUTPUT_FILE, "wb") as f:
        pickle.dump(tokens, f)

    print("Tokenized corpus saved to:", OUTPUT_FILE)


# -----------------------------------------------------------
# Step 5: run script
# -----------------------------------------------------------

if __name__ == "__main__":

    lines = load_corpus()

    tokenized_documents = tokenize_documents(lines)

    save_tokens(tokenized_documents)