"""
metrics.py

Evaluates generated names using two metrics:

1) Novelty
2) Diversity

Instead of printing results to the console, the evaluation
summary is written to a text file in the results directory.
"""


TRAIN_FILE = "data/TrainingNames.txt"

RNN_FILE = "results/rnn_names.txt"
BLSTM_FILE = "results/blstm_names.txt"
ATTENTION_FILE = "results/attention_names.txt"
OUTPUT_FILE = "results/evaluation_results.txt"

def load_names(path):
    """
    Loads names from a text file.
    """

    with open(path, "r") as f:
        names = [line.strip().lower() for line in f.readlines()]

    return names


def compute_novelty(generated, training_set):
    """
    Novelty = generated names not present in training set
              divided by total generated names.
    """

    new_names = []

    for name in generated:
        if name not in training_set:
            new_names.append(name)

    novelty = len(new_names) / len(generated)

    return novelty


def compute_diversity(generated):
    """
    Diversity = number of unique generated names
                divided by total generated names.
    """

    unique_names = set(generated)

    diversity = len(unique_names) / len(generated)

    return diversity


def evaluate_model(name, generated, training_set):
    """
    Computes evaluation metrics for one model
    and returns a formatted string.
    """

    novelty = compute_novelty(generated, training_set)
    diversity = compute_diversity(generated)

    result = []
    result.append(name)
    result.append("-" * len(name))
    result.append(f"Total Generated : {len(generated)}")
    result.append(f"Novelty Rate    : {novelty:.4f}")
    result.append(f"Diversity       : {diversity:.4f}")
    result.append("")

    return "\n".join(result)


def main():

    training_names = set(load_names(TRAIN_FILE))

    rnn_names = load_names(RNN_FILE)
    blstm_names = load_names(BLSTM_FILE)
    attention_names = load_names(ATTENTION_FILE)

    results = []

    results.append("MODEL COMPARISON")
    results.append("=================\n")

    results.append(evaluate_model("Vanilla RNN", rnn_names, training_names))
    results.append(evaluate_model("BLSTM", blstm_names, training_names))
    results.append(evaluate_model("Attention RNN", attention_names, training_names))

    # Save results to file
    with open(OUTPUT_FILE, "w") as f:
        f.write("\n".join(results))

    print(f"Evaluation results saved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()