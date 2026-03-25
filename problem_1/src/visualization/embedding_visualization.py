"""
Script: embedding_visualization.py

Purpose
-------
This script visualizes the learned word embeddings by projecting
high-dimensional vectors into a 2D space.

Two dimensionality reduction techniques are used:

1. PCA  (Principal Component Analysis)
2. t-SNE (t-distributed Stochastic Neighbor Embedding)

The visualizations help understand whether semantically
related words form clusters in the embedding space.

Author: Kapil
"""

import pickle
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
from gensim.models import Word2Vec
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE


# -------------------------------------------------------
# Paths
# -------------------------------------------------------

TOKEN_FILE = Path("data/cleaned/corpus_tokens.pkl")
GENSIM_MODEL_DIR = Path("models/gensim")

RESULT_DIR = Path("results")
RESULT_DIR.mkdir(parents=True, exist_ok=True)


# -------------------------------------------------------
# Load vocabulary
# -------------------------------------------------------

def load_vocab():

    with open(TOKEN_FILE, "rb") as f:
        docs = pickle.load(f)

    words = []

    for doc in docs:
        words.extend(doc)

    vocab = list(set(words))

    return vocab


# -------------------------------------------------------
# Extract embeddings from a gensim model
# -------------------------------------------------------

def load_embeddings(model_path, max_words=200):

    model = Word2Vec.load(str(model_path))

    words = model.wv.index_to_key[:max_words]

    vectors = np.array([model.wv[w] for w in words])

    return words, vectors


# -------------------------------------------------------
# PCA visualization
# -------------------------------------------------------

def plot_pca(words, vectors):

    pca = PCA(n_components=2)

    coords = pca.fit_transform(vectors)

    plt.figure(figsize=(12, 8))

    for i, word in enumerate(words):

        x, y = coords[i]

        plt.scatter(x, y)

        plt.text(x, y, word, fontsize=9)

    plt.title("Word Embedding Visualization (PCA)")

    plt.savefig(RESULT_DIR / "pca_embeddings.png")

    plt.close()

    print("Saved PCA visualization")


# -------------------------------------------------------
# t-SNE visualization
# -------------------------------------------------------

def plot_tsne(words, vectors):

    tsne = TSNE(n_components=2, perplexity=30, random_state=42)

    coords = tsne.fit_transform(vectors)

    plt.figure(figsize=(12, 8))

    for i, word in enumerate(words):

        x, y = coords[i]

        plt.scatter(x, y)

        plt.text(x, y, word, fontsize=9)

    plt.title("Word Embedding Visualization (t-SNE)")

    plt.savefig(RESULT_DIR / "tsne_embeddings.png")

    plt.close()

    print("Saved t-SNE visualization")


# -------------------------------------------------------
# Run visualization
# -------------------------------------------------------

def run():

    # choose one gensim model for visualization
    model_path = list(GENSIM_MODEL_DIR.glob("*.model"))[0]

    print("Using model:", model_path)

    words, vectors = load_embeddings(model_path)

    plot_pca(words, vectors)

    plot_tsne(words, vectors)


# -------------------------------------------------------
# Main
# -------------------------------------------------------

if __name__ == "__main__":

    run()