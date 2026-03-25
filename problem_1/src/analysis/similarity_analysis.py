"""
Script: similarity_analysis.py

Purpose
-------
This script evaluates the semantic structure captured by the
trained Word2Vec embeddings.

For a given set of query words, the script computes the
nearest neighboring words using cosine similarity.

Both implementations are evaluated:
1. Gensim Word2Vec models
2. Scratch Word2Vec embeddings

The top 5 most similar words are printed and saved so that
they can be used in the assignment report.

Author: Kapil
"""

import numpy as np
import pickle
from pathlib import Path
from gensim.models import Word2Vec


# ------------------------------------------------------------
# Paths
# ------------------------------------------------------------

TOKEN_FILE = Path("data/cleaned/corpus_tokens.pkl")

GENSIM_MODEL_DIR = Path("models/gensim")
SCRATCH_MODEL_DIR = Path("models/scratch")

RESULT_FILE = Path("results/similarity_results.txt")
RESULT_FILE.parent.mkdir(parents=True, exist_ok=True)


# ------------------------------------------------------------
# Words to evaluate
# ------------------------------------------------------------

query_words = ["research", "student", "phd", "exam"]


# ------------------------------------------------------------
# Cosine similarity
# ------------------------------------------------------------

def cosine_similarity(a, b):

    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))


# ------------------------------------------------------------
# Load vocabulary
# ------------------------------------------------------------

def load_vocab():

    with open(TOKEN_FILE, "rb") as f:
        docs = pickle.load(f)

    words = []

    for doc in docs:
        words.extend(doc)

    vocab = list(set(words))

    word_to_index = {w: i for i, w in enumerate(vocab)}
    index_to_word = {i: w for w, i in word_to_index.items()}

    return vocab, word_to_index, index_to_word


# ------------------------------------------------------------
# Scratch nearest neighbors
# ------------------------------------------------------------

def nearest_neighbors_scratch(embeddings, word, vocab, word_to_index):

    if word not in word_to_index:
        return []

    word_vec = embeddings[word_to_index[word]]

    scores = []

    for w in vocab:

        idx = word_to_index[w]

        vec = embeddings[idx]

        sim = cosine_similarity(word_vec, vec)

        scores.append((w, sim))

    scores.sort(key=lambda x: x[1], reverse=True)

    return scores[1:6]


# ------------------------------------------------------------
# Analyze gensim models
# ------------------------------------------------------------

def analyze_gensim_models():

    results = []

    for model_file in GENSIM_MODEL_DIR.glob("*.model"):

        model = Word2Vec.load(str(model_file))

        results.append(f"\n===== GENSIM MODEL: {model_file.name} =====\n")

        for word in query_words:

            if word in model.wv:

                neighbors = model.wv.most_similar(word, topn=5)

                results.append(f"\nWord: {word}")

                for i, (w, score) in enumerate(neighbors, 1):

                    results.append(f"{i}. {w} ({score:.4f})")

    return results


# ------------------------------------------------------------
# Analyze scratch models
# ------------------------------------------------------------

def analyze_scratch_models(vocab, word_to_index):

    results = []

    for model_file in SCRATCH_MODEL_DIR.glob("*.npy"):

        embeddings = np.load(model_file)

        results.append(f"\n===== SCRATCH MODEL: {model_file.name} =====\n")

        for word in query_words:

            neighbors = nearest_neighbors_scratch(
                embeddings,
                word,
                vocab,
                word_to_index
            )

            results.append(f"\nWord: {word}")

            for i, (w, score) in enumerate(neighbors, 1):

                results.append(f"{i}. {w} ({score:.4f})")

    return results


# ------------------------------------------------------------
# Run analysis
# ------------------------------------------------------------

def run():

    vocab, word_to_index, index_to_word = load_vocab()

    results = []

    results.append("Semantic Similarity Analysis")
    results.append("============================")

    results.extend(analyze_gensim_models())

    results.extend(analyze_scratch_models(vocab, word_to_index))

    with open(RESULT_FILE, "w") as f:

        for line in results:
            f.write(line + "\n")

    print("Similarity analysis saved to:", RESULT_FILE)


# ------------------------------------------------------------
# Main
# ------------------------------------------------------------

if __name__ == "__main__":

    run()