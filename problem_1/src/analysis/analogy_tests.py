"""
Script: analogy_tests.py

Purpose
-------
This script performs analogy reasoning experiments using the
trained Word2Vec embeddings.

Analogy reasoning tests whether the learned embeddings capture
semantic relationships between words.

Both implementations are tested:

1. Gensim Word2Vec models
2. Scratch Word2Vec embeddings

Author: Kapil
"""

import numpy as np
import pickle
from pathlib import Path
from gensim.models import Word2Vec


# --------------------------------------------------------
# Paths
# --------------------------------------------------------

TOKEN_FILE = Path("data/cleaned/corpus_tokens.pkl")

GENSIM_MODEL_DIR = Path("models/gensim")
SCRATCH_MODEL_DIR = Path("models/scratch")

RESULT_FILE = Path("results/analogy_results.txt")
RESULT_FILE.parent.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------------
# Analogy tasks
# --------------------------------------------------------

analogy_tasks = [

    ("ug", "btech", "pg"),
    ("student", "professor", "phd"),
    ("research", "laboratory", "teaching"),
    ("btech", "undergraduate", "phd")

]


# --------------------------------------------------------
# Cosine similarity
# --------------------------------------------------------

def cosine_similarity(a, b):

    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))


# --------------------------------------------------------
# Load vocabulary
# --------------------------------------------------------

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


# --------------------------------------------------------
# Analogy using scratch embeddings
# --------------------------------------------------------

def analogy_scratch(embeddings, word_to_index, index_to_word, w1, w2, w3):

    if w1 not in word_to_index or w2 not in word_to_index or w3 not in word_to_index:
        return "N/A"

    vec = embeddings[word_to_index[w2]] - embeddings[word_to_index[w1]] + embeddings[word_to_index[w3]]

    scores = []

    for idx in range(len(embeddings)):

        candidate_vec = embeddings[idx]

        sim = cosine_similarity(vec, candidate_vec)

        scores.append((index_to_word[idx], sim))

    scores.sort(key=lambda x: x[1], reverse=True)

    return scores[0][0]


# --------------------------------------------------------
# Evaluate gensim models
# --------------------------------------------------------

def evaluate_gensim():

    results = []

    for model_file in GENSIM_MODEL_DIR.glob("*.model"):

        model = Word2Vec.load(str(model_file))

        results.append(f"\n===== GENSIM MODEL: {model_file.name} =====")

        for w1, w2, w3 in analogy_tasks:

            try:

                result = model.wv.most_similar(
                    positive=[w2, w3],
                    negative=[w1],
                    topn=1
                )[0][0]

            except:

                result = "N/A"

            results.append(f"\n{w1} : {w2} :: {w3} : {result}")

    return results


# --------------------------------------------------------
# Evaluate scratch models
# --------------------------------------------------------

def evaluate_scratch(vocab, word_to_index, index_to_word):

    results = []

    for model_file in SCRATCH_MODEL_DIR.glob("*.npy"):

        embeddings = np.load(model_file)

        results.append(f"\n===== SCRATCH MODEL: {model_file.name} =====")

        for w1, w2, w3 in analogy_tasks:

            result = analogy_scratch(
                embeddings,
                word_to_index,
                index_to_word,
                w1,
                w2,
                w3
            )

            results.append(f"\n{w1} : {w2} :: {w3} : {result}")

    return results


# --------------------------------------------------------
# Run experiments
# --------------------------------------------------------

def run():

    vocab, word_to_index, index_to_word = load_vocab()

    results = []

    results.append("Word Analogy Experiments")
    results.append("========================")

    results.extend(evaluate_gensim())

    results.extend(evaluate_scratch(vocab, word_to_index, index_to_word))

    with open(RESULT_FILE, "w") as f:

        for line in results:
            f.write(line + "\n")

    print("Analogy results saved to:", RESULT_FILE)


# --------------------------------------------------------
# Main
# --------------------------------------------------------

if __name__ == "__main__":

    run()