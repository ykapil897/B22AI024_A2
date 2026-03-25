"""
Script: wordcloud_visualization.py

Purpose:
This script generates a Word Cloud visualization for the
training corpus used in the Word2Vec assignment.

A Word Cloud visually represents the most frequent words
in the dataset. Words that appear more frequently in the
corpus are displayed with larger font sizes.

This visualization helps in quickly understanding the
dominant themes present in the IIT Jodhpur academic
documents.

Author: Kapil
"""

import pickle
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
from wordcloud import WordCloud


# -----------------------------------------------------------
# Step 1: Define file paths
# -----------------------------------------------------------

TOKEN_FILE = Path("data/cleaned/corpus_tokens.pkl")
OUTPUT_IMAGE = Path("results/wordcloud.png")

OUTPUT_IMAGE.parent.mkdir(parents=True, exist_ok=True)


# -----------------------------------------------------------
# Step 2: Load tokenized corpus
# -----------------------------------------------------------

def load_tokens():
    """
    Load the tokenized corpus generated during preprocessing.

    The corpus is stored as a list where each element
    represents a document containing a list of tokens.
    """

    with open(TOKEN_FILE, "rb") as f:
        tokenized_docs = pickle.load(f)

    return tokenized_docs


# -----------------------------------------------------------
# Step 3: Compute word frequencies
# -----------------------------------------------------------

def compute_frequencies(tokenized_docs):
    """
    Flatten all tokens from the documents and compute
    word frequency distribution.
    """

    all_tokens = []

    for doc in tokenized_docs:
        all_tokens.extend(doc)

    word_freq = Counter(all_tokens)

    return word_freq


# -----------------------------------------------------------
# Step 4: Generate word cloud
# -----------------------------------------------------------

def generate_wordcloud(word_freq):
    """
    Create a Word Cloud image where more frequent words
    appear larger than less frequent words.
    """

    wc = WordCloud(
        width=1000,
        height=600,
        background_color="white"
    )

    wc.generate_from_frequencies(word_freq)

    return wc


# -----------------------------------------------------------
# Step 5: Save visualization
# -----------------------------------------------------------

def save_wordcloud(wc):

    plt.figure(figsize=(12, 6))

    plt.imshow(wc, interpolation="bilinear")

    plt.axis("off")

    plt.title("Word Cloud of IIT Jodhpur Academic Corpus")

    plt.savefig(OUTPUT_IMAGE, bbox_inches="tight")

    plt.close()

    print("Word cloud saved to:", OUTPUT_IMAGE)


# -----------------------------------------------------------
# Step 6: Run the pipeline
# -----------------------------------------------------------

if __name__ == "__main__":

    # load tokens
    tokenized_docs = load_tokens()

    # compute frequencies
    word_freq = compute_frequencies(tokenized_docs)

    # generate word cloud
    wc = generate_wordcloud(word_freq)

    # save image
    save_wordcloud(wc)