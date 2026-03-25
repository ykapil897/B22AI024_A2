"""
Script: train_word2vec_gensim.py

Purpose:
This script trains Word2Vec models using the Gensim library.

Two architectures are trained:
1. CBOW
2. Skip-gram with negative sampling

Multiple hyperparameter configurations are used so that
we can analyze how embedding dimension, context window,
and negative samples influence the learned embeddings.

Author: Kapil
"""

import pickle
from pathlib import Path
from gensim.models import Word2Vec


# -------------------------------------------------------
# Step 1: Paths
# -------------------------------------------------------

TOKEN_FILE = Path("data/cleaned/corpus_tokens.pkl")

GENSIM_MODEL_DIR = Path("models/gensim")
GENSIM_MODEL_DIR.mkdir(parents=True, exist_ok=True)


# -------------------------------------------------------
# Step 2: Load corpus
# -------------------------------------------------------

def load_corpus():

    with open(TOKEN_FILE, "rb") as f:
        tokenized_docs = pickle.load(f)

    return tokenized_docs


# -------------------------------------------------------
# Step 3: Experiment configurations
# -------------------------------------------------------

experiments = [

    {"dim":100, "window":5, "negative":5},
    {"dim":200, "window":5, "negative":5},
    {"dim":100, "window":10, "negative":5},
    {"dim":100, "window":5, "negative":10},

]


# -------------------------------------------------------
# Step 4: Train models
# -------------------------------------------------------

def train_models(sentences):

    for config in experiments:

        dim = config["dim"]
        window = config["window"]
        negative = config["negative"]

        print(f"\nTraining configuration: dim={dim}, window={window}, negative={negative}")

        # ---------------------------
        # CBOW Model
        # ---------------------------

        cbow_model = Word2Vec(
            sentences=sentences,
            vector_size=dim,
            window=window,
            negative=negative,
            sg=0,            # 0 = CBOW
            min_count=1,
            workers=4,
            epochs=10
        )

        cbow_path = GENSIM_MODEL_DIR / f"cbow_dim{dim}_win{window}_neg{negative}.model"

        cbow_model.save(str(cbow_path))

        print("Saved:", cbow_path)


        # ---------------------------
        # Skip-gram Model
        # ---------------------------

        skip_model = Word2Vec(
            sentences=sentences,
            vector_size=dim,
            window=window,
            negative=negative,
            sg=1,           # 1 = Skip-gram
            min_count=1,
            workers=4,
            epochs=10
        )

        skip_path = GENSIM_MODEL_DIR / f"skipgram_dim{dim}_win{window}_neg{negative}.model"

        skip_model.save(str(skip_path))

        print("Saved:", skip_path)


# -------------------------------------------------------
# Step 5: Run
# -------------------------------------------------------

if __name__ == "__main__":

    corpus = load_corpus()

    train_models(corpus)