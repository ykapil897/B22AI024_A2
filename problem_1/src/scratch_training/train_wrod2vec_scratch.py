"""
Script: train_word2vec_scratch.py

Purpose
-------
This script implements Word2Vec training completely from scratch
using NumPy. The goal is to understand how word embeddings are
learned without relying on libraries such as Gensim.

Two architectures are implemented:

1. CBOW
2. Skip-gram

Training is performed using negative sampling.

The same experiment configurations used in the Gensim
implementation are also applied here so that both
implementations can be compared fairly.

Author: Kapil
"""

import pickle
import numpy as np
from pathlib import Path
from collections import Counter
import random


# ---------------------------------------------------------
# Paths
# ---------------------------------------------------------

TOKEN_FILE = Path("data/cleaned/corpus_tokens.pkl")

MODEL_DIR = Path("models/scratch")
MODEL_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------
# Load tokenized corpus
# ---------------------------------------------------------

def load_corpus():

    with open(TOKEN_FILE, "rb") as f:
        docs = pickle.load(f)

    return docs


# ---------------------------------------------------------
# Build vocabulary
# ---------------------------------------------------------

def build_vocab(docs):

    all_words = []

    for doc in docs:
        all_words.extend(doc)

    vocab = list(set(all_words))

    word_to_index = {w: i for i, w in enumerate(vocab)}
    index_to_word = {i: w for w, i in word_to_index.items()}

    return vocab, word_to_index, index_to_word


# ---------------------------------------------------------
# Generate skip-gram training pairs
# ---------------------------------------------------------

def generate_skipgram_pairs(docs, window):

    pairs = []

    for doc in docs:

        for i, word in enumerate(doc):

            start = max(0, i - window)
            end = min(len(doc), i + window + 1)

            for j in range(start, end):

                if i != j:
                    pairs.append((word, doc[j]))

    return pairs


# ---------------------------------------------------------
# Generate CBOW training pairs
# ---------------------------------------------------------

def generate_cbow_pairs(docs, window):

    pairs = []

    for doc in docs:

        for i, word in enumerate(doc):

            start = max(0, i - window)
            end = min(len(doc), i + window + 1)

            context = []

            for j in range(start, end):

                if i != j:
                    context.append(doc[j])

            if len(context) > 0:
                pairs.append((context, word))

    return pairs


# ---------------------------------------------------------
# Sigmoid function
# ---------------------------------------------------------

def sigmoid(x):

    return 1 / (1 + np.exp(-x))


# ---------------------------------------------------------
# Negative sampling
# ---------------------------------------------------------

def sample_negative(vocab_size, positive_index, num_samples):

    negatives = []

    while len(negatives) < num_samples:

        rand_index = random.randint(0, vocab_size - 1)

        if rand_index != positive_index:
            negatives.append(rand_index)

    return negatives


# ---------------------------------------------------------
# Skip-gram training
# ---------------------------------------------------------

def train_skipgram(pairs, vocab_size, word_to_index, dim, neg_samples):

    # initialize embeddings
    W_in = np.random.randn(vocab_size, dim) * 0.01
    W_out = np.random.randn(vocab_size, dim) * 0.01

    learning_rate = 0.025

    for center_word, context_word in pairs[:10000]:

        center_idx = word_to_index[center_word]
        context_idx = word_to_index[context_word]

        center_vec = W_in[center_idx]

        # positive sample
        score = sigmoid(np.dot(center_vec, W_out[context_idx]))

        grad = learning_rate * (1 - score)

        W_out[context_idx] += grad * center_vec
        W_in[center_idx] += grad * W_out[context_idx]

        # negative samples
        negatives = sample_negative(vocab_size, context_idx, neg_samples)

        for neg_idx in negatives:

            score_neg = sigmoid(np.dot(center_vec, W_out[neg_idx]))

            grad_neg = learning_rate * (0 - score_neg)

            W_out[neg_idx] += grad_neg * center_vec
            W_in[center_idx] += grad_neg * W_out[neg_idx]

    return W_in


# ---------------------------------------------------------
# CBOW training
# ---------------------------------------------------------

def train_cbow(pairs, vocab_size, word_to_index, dim, neg_samples):

    W_in = np.random.randn(vocab_size, dim) * 0.01
    W_out = np.random.randn(vocab_size, dim) * 0.01

    learning_rate = 0.025

    for context_words, target_word in pairs[:10000]:

        context_indices = [word_to_index[w] for w in context_words]

        target_idx = word_to_index[target_word]

        context_vec = np.mean(W_in[context_indices], axis=0)

        score = sigmoid(np.dot(context_vec, W_out[target_idx]))

        grad = learning_rate * (1 - score)

        W_out[target_idx] += grad * context_vec

        for idx in context_indices:
            W_in[idx] += grad * W_out[target_idx]

        negatives = sample_negative(vocab_size, target_idx, neg_samples)

        for neg_idx in negatives:

            score_neg = sigmoid(np.dot(context_vec, W_out[neg_idx]))

            grad_neg = learning_rate * (0 - score_neg)

            W_out[neg_idx] += grad_neg * context_vec

            for idx in context_indices:
                W_in[idx] += grad_neg * W_out[neg_idx]

    return W_in


# ---------------------------------------------------------
# Experiment configurations
# ---------------------------------------------------------

experiments = [

    {"dim": 100, "window": 5, "negative": 5},
    {"dim": 200, "window": 5, "negative": 5},
    {"dim": 100, "window": 10, "negative": 5},
    {"dim": 100, "window": 5, "negative": 10}

]


# ---------------------------------------------------------
# Run experiments
# ---------------------------------------------------------

def run_experiments():

    docs = load_corpus()

    vocab, word_to_index, index_to_word = build_vocab(docs)

    vocab_size = len(vocab)

    print("Vocabulary size:", vocab_size)

    for config in experiments:

        dim = config["dim"]
        window = config["window"]
        neg = config["negative"]

        print("\nTraining configuration:", config)

        # Skip-gram training
        skip_pairs = generate_skipgram_pairs(docs, window)

        skip_embeddings = train_skipgram(
            skip_pairs,
            vocab_size,
            word_to_index,
            dim,
            neg
        )

        skip_file = MODEL_DIR / f"skipgram_dim{dim}_win{window}_neg{neg}.npy"

        np.save(skip_file, skip_embeddings)

        print("Saved:", skip_file)


        # CBOW training
        cbow_pairs = generate_cbow_pairs(docs, window)

        cbow_embeddings = train_cbow(
            cbow_pairs,
            vocab_size,
            word_to_index,
            dim,
            neg
        )

        cbow_file = MODEL_DIR / f"cbow_dim{dim}_win{window}_neg{neg}.npy"

        np.save(cbow_file, cbow_embeddings)

        print("Saved:", cbow_file)


# ---------------------------------------------------------
# Main
# ---------------------------------------------------------

if __name__ == "__main__":

    run_experiments()