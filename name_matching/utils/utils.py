import math
import random
import re
import string
from collections import Counter
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib import pyplot as plt
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from pydantic import BaseModel, Field
from sklearn.metrics import (
    adjusted_rand_score,
    auc,
    completeness_score,
    homogeneity_score,
    normalized_mutual_info_score,
    precision_recall_curve,
    roc_curve,
    v_measure_score,
)
from sklearn.metrics.cluster import pair_confusion_matrix
from tqdm import tqdm

from name_matching.config import read_config

# Instantiate configuration class
config = read_config()

# String manipulation libraries
ps = PorterStemmer()

# Regex patterns
STOPWORDS = [word.upper() for word in stopwords.words("english")]
REPLACE_BY_SPACE_RE = re.compile("[/(){}\[\]\|@,;]")


# Define the Pydantic model for the response
class AliasesResponse(BaseModel):
    aliases: List[str] = Field(
        description="List of valid aliases for the given name",
        max_length=10,
        min_length=1,
    )


class WordSegmenter:
    def __init__(self, corpus: List[str], min_freq: int = 3):
        # 1. Count all occurrences in the corpus
        raw_counts = Counter(corpus)

        # 2. Build frequency dictionary from your corpus
        # Only keep words that are 'frequent enough' (occur at least min_freq times)
        self.counts = {
            word: count for word, count in raw_counts.items() if count >= min_freq
        }

        self.total = sum(self.counts.values())
        self.max_word_length = (
            max(len(w) for w in self.counts.keys()) if self.counts else 0
        )

    def word_prob(self, word):
        """Returns the probability of a word. Handles unknown words with a low default."""
        # If the word was filtered out (infrequent), return 0 probability
        if self.total > 0 and word in self.counts:
            return self.counts[word] / self.total
        return 0

    def segment(self, text):
        """Splits concatenated text using dynamic programming (Viterbi)."""
        n = len(text)
        # dp[i] stores the max probability of a valid segmentation of text[:i]
        # best_split[i] stores the starting index of the last word in that segmentation
        dp = [1.0] + [0.0] * n
        best_split = [0] * (n + 1)

        for i in range(1, n + 1):
            # Check every possible preceding split point
            # Optimization: only check up to the maximum word length in your corpus
            for j in range(max(0, i - self.max_word_length), i):
                word = text[j:i]
                prob = dp[j] * self.word_prob(word)
                if prob >= dp[i]:
                    dp[i] = prob
                    best_split[i] = j

        # If dp[n] is 0, no valid split was found using only 'reasonable' words
        if dp[n] == 0:
            return text

        # Backtrack to find the words
        words = []
        curr = n
        while curr > 0:
            words.append(text[best_split[curr] : curr])
            curr = best_split[curr]

        return " ".join(reversed(words))


def process_text_standard(
    text: str,
    remove_numbers: bool = True,
    remove_stopwords: bool = True,
    stem: bool = False,
) -> str:
    """
    Standard procedure to normalize free text.

    :param text: Input free text
    :param remove_numbers: Whether to remove numeric tokens
    :param remove_stopwords: Whether to remove stopwords
    :param stem: Whether to stem the words in text
    :return: Normalized output text
    """

    # Remove non-word symbols
    processed_text = REPLACE_BY_SPACE_RE.sub(" ", text)

    # Remove punctuations
    processed_text = re.sub(r"[^\w\s]", " ", processed_text)

    if remove_numbers:
        processed_text = remove_or_extract_numeric_tokens(
            processed_text, is_removal=True
        )
    else:
        processed_text = " ".join(processed_text.split())

    if remove_stopwords:
        processed_text = " ".join(
            [w for w in processed_text.split() if w not in STOPWORDS]
        )

    if stem:
        # Stem the words
        processed_text = " ".join([ps.stem(w) for w in processed_text.split()])

    return processed_text


def remove_or_extract_numeric_tokens(text: str, is_removal: bool = True) -> str:
    """
    Removes or extracts numeric tokens from the input text.

    :param text: Input text
    :param is_removal: Flag indicating if numeric tokens are removed from text or extracted and returned
    :return: Output string
    """

    tokens = text.split()

    if is_removal:
        new_tokens = [token for token in tokens if not token.isnumeric()]
    else:
        # Numeric tokens are extracted and returned
        new_tokens = [token for token in tokens if token.isnumeric()]

    new_text = " ".join(new_tokens)
    return new_text


def generate_typo_name(name: str, prob_flip: float = 0.25) -> str:
    """
    Generates random typo errors in string name.

    :param name: Input string name
    :param prob_flip: Probability of error per string token
    :return: Output string (with typos)
    """

    assert 0 < prob_flip < 1, "Invalid probability passed!"

    if len(name) == 0:
        return ""

    typo_name = []
    name_tokens = name.split()
    rand_set = string.ascii_uppercase + " "

    for token in name_tokens:
        rand = random.random()
        if rand <= prob_flip:
            idx = random.choice(range(len(token)))
            new_token = "".join(
                [
                    token[i] if i != idx else random.choice(rand_set)
                    for i in range(len(token))
                ]
            )
            typo_name.append(new_token)
        else:
            typo_name.append(token)

    typo_name = " ".join(typo_name)
    return typo_name


def get_mistral_response(
    client=None,
    system_prompt="",
    user_prompt="",
    model="mistral-small-latest",
    messages=[],
):
    """
    Get response from Mistral model.
    """

    assert client is not None, "Mistral client cannot be None!"
    assert model, "Model name cannot be empty!"

    if len(messages) == 0:
        assert len(user_prompt) > 0, "User prompt cannot be empty!"

        chat_response = client.chat.complete(
            model=model,
            messages=[
                {
                    "role": "system",
                    "content": system_prompt,
                    "role": "user",
                    "content": user_prompt,
                },
            ],
        )
    else:
        chat_response = client.chat.complete(model=model, messages=messages)

    return chat_response.choices[0].message.content


def generate_aliases(
    client, system_prompt, full_name, first_name="", last_name="", model="gpt-4.1-mini"
):
    """
    Generate aliases for a given name with prompt caching enabled.
    """

    assert client is not None, "OpenAI client cannot be None!"

    # Create the user prompt with the parameters
    if first_name and last_name:
        user_prompt = (
            f"Full name: {full_name}\nFirst name: {first_name}\nLast name: {last_name}"
        )
    else:
        user_prompt = f"Organization name: {full_name}"

    # Make the API call with prompt caching
    response = client.chat.completions.parse(
        model=model,
        messages=[
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": system_prompt,
                        "cache_control": {"type": "ephemeral"},  # Enable caching
                    }
                ],
            },
            {"role": "user", "content": user_prompt},
        ],
        response_format=AliasesResponse,
        temperature=0.7,
        max_tokens=200,
    )

    # Extract the parsed Pydantic object
    aliases_obj = response.choices[0].message.parsed

    # Return as comma-separated string
    return "; ".join(aliases_obj.aliases)


def plot_roc_auc(
    y_test: List[float], y_pred_prob: List[float], filename_out: str = ""
) -> None:
    """
    Plots the ROC curve and computes its AUC.

    :param y_test: List of truth values
    :param y_pred_prob: List of predicted probabilities
    :param filename_out: Output filename (figure)
    """

    assert len(y_test) == len(y_pred_prob), "Input lists are not of the same length!"

    fpr, tpr, _ = roc_curve(y_test, y_pred_prob)
    roc_auc = auc(fpr, tpr) * 100

    plt.title("Receiver Operating Characteristic")
    plt.plot(fpr, tpr, "b", label=f"AUC = {roc_auc:.2f}%")
    plt.legend(loc="lower right")
    plt.plot([0, 1], [0, 1], "r--")
    plt.xlim([0, 1])
    plt.ylim([0, 1])
    plt.ylabel("True Positive Rate")
    plt.xlabel("False Positive Rate")
    # plt.show()

    if len(filename_out) > 0:
        # Save figure to disk
        plt.savefig(filename_out, bbox_inches="tight")
    plt.close()


def plot_precision_recall_auc(
    y_test: List[float], y_pred_prob: List[float], filename_out: str = ""
) -> float:
    """
    Plots the Precision-Recall curve and computes its AUC.

    :param y_test: List of truth values
    :param y_pred_prob: List of predicted probabilities
    :param filename_out: Output filename (figure)
    :return: PR-AUC score
    """

    assert len(y_test) == len(y_pred_prob), "Input lists are not of the same length!"

    precision, recall, _ = precision_recall_curve(y_test, y_pred_prob)
    pr_auc = auc(recall, precision) * 100

    plt.title("Precision-Recall Curve")
    plt.plot(recall, precision, "b", label=f"AUC = {pr_auc:.2f}%")
    plt.legend(loc="lower left")
    plt.xlim([0, 1])
    plt.ylim([0, 1])
    plt.ylabel("Precision")
    plt.xlabel("Recall")
    # plt.show()

    if len(filename_out) > 0:
        # Save figure to disk
        plt.savefig(filename_out, bbox_inches="tight")
    plt.close()

    return pr_auc


def plot_cluster_distribution(
    df_pred, full_name_col, canonical_name_col, filename_out: str = ""
) -> None:
    # 1. Calculate cluster sizes for Ground Truth and Prediction
    # Assuming 'FULL_NM' is the Ground Truth Entity ID
    # and 'CANONICAL_NAME' is the Predicted Entity ID
    gt_counts = df_pred.groupby(full_name_col).size().values
    pred_counts = df_pred.groupby(canonical_name_col).size().values

    # 2. Visualisation
    plt.figure(figsize=(10, 6))

    # We use a histogram with discrete bins to represent the count of members
    # np.arange helps align the bars to the integer tick marks
    max_size = max(gt_counts.max(), pred_counts.max())
    bins = np.arange(1, max_size + 2) - 0.5

    plt.hist(
        [gt_counts, pred_counts],
        bins=bins,
        label=["Ground Truth", "Predicted"],
        color=["#2c3e50", "#e74c3c"],  # Navy and Red
        alpha=0.8,
        rwidth=0.8,
    )

    plt.title("Cluster Size Distribution: Ground Truth vs. Predicted", fontsize=14)
    plt.xlabel("Number of Aliases per Entity", fontsize=12)
    plt.ylabel("Frequency (Number of Entities)", fontsize=12)
    plt.xticks(range(1, int(max_size) + 1))
    plt.legend()
    plt.grid(axis="y", linestyle="--", alpha=0.4)
    plt.tight_layout()
    # plt.show()

    if len(filename_out) > 0:
        # Save figure to disk
        plt.savefig(filename_out, bbox_inches="tight")
    plt.close()


def preprocess_names(name_list=List[str]) -> List[str]:
    """
    String standardization: Remove numbers, punctuations, white spaces, uppercasing, etc.
    """

    standardized = []

    for name in tqdm(name_list):
        # 1. Collapse acronyms separated by dots: 'U.S.A.' -> 'USA'
        # Only collapse if a dot follows a single letter
        clean = re.sub(r"\b([a-zA-Z])\.", r"\1", name, flags=re.IGNORECASE)

        # 2. Collapse acronyms separated by hyphens: e-mail -> email, U-S-A -> USA
        # Merge words connected by hyphens if they are purely alphabetical, repeatedly to handle multiple hyphens
        while "-" in clean:
            next_clean = re.sub(
                r"([a-zA-Z])-([a-zA-Z])", r"\1\2", clean, flags=re.IGNORECASE
            )
            if next_clean == clean:
                break
            clean = next_clean

        # 3. Replace non-alphabet characters (numbers, etc.) with a space and upper case the rest
        clean = re.sub(r"[^a-zA-Z]", " ", clean).upper()

        # 4. Replace multiple spaces with a single space and trim edges
        clean = re.sub(r"\s+", " ", clean).strip()

        # 5. Collapse spaced-acronyms ('U S A Company' becomes 'USA Company')
        # \b[A-Z]\s ensures we only target TRUE single letters, avoiding the 'O' in 'CO'
        while True:
            new_clean = re.sub(r"\b([A-Z])\s(?=[A-Z]\b)", r"\1", clean)
            if new_clean == clean:
                break
            clean = new_clean

        standardized.append(clean)

    return standardized


def get_clean_names(names: List[str], freq=25) -> List[str]:
    """
    Further clean the standardized names using:
    1. Autocorrect -- not implemented
    2. Word segmentation -- useful for splitting 'frequent' tokens
    """

    corpus = [tok for name in names for tok in name.split()]
    segmenter = WordSegmenter(corpus, min_freq=freq)
    clean_names = []

    for name in tqdm(names):
        clean_toks = [segmenter.segment(tok) for tok in name.split()]
        clean_name = " ".join(clean_toks)
        clean_names.append(clean_name)

    return clean_names


def get_idf_vectors(names: List[str]) -> Dict[str, float]:
    """
    Compute the IDF vectors for all tokens in the corpus
    """

    # Compute the document frequency
    df = Counter(tok for name in names for tok in set(name.split()))

    # Smooth IDF
    idf = {tok: math.log((len(names) + 1) / (freq + 1)) + 1 for tok, freq in df.items()}

    return idf


def process_df_names(
    full_name_col: str, std_name_col: str, df_names: pd.DataFrame
) -> pd.DataFrame:
    """
    1. Pre-process (standardize) the names
    2. Remove rows with empty names
    3. Deduplicate processed names
    """

    # Drop NA cols
    df_names.dropna(subset=[full_name_col], inplace=True, ignore_index=True)

    # String pre-processing
    std_names = preprocess_names(df_names[full_name_col].tolist())
    df_names[std_name_col] = std_names

    # Remove rows with empty names post-processing
    df_names = df_names[df_names[std_name_col] != ""]

    # Deduplicate the names
    df_names.drop_duplicates(subset=[std_name_col], inplace=True, ignore_index=True)

    return df_names


def eval_er_pairwise(
    labels_true, labels_pred, filename_out: str = ""
) -> Dict[str, float]:
    """
    Calculates pairwise ER metrics.
    """

    # Compute the clustering metrics
    ari = adjusted_rand_score(labels_true, labels_pred)
    nmi = normalized_mutual_info_score(labels_true, labels_pred)
    homogeneity = homogeneity_score(labels_true, labels_pred)
    completeness = completeness_score(labels_true, labels_pred)
    v_measure = v_measure_score(labels_true, labels_pred)

    # Get the 2x2 contingency matrix for pairs
    # [ [TN, FP], [FN, TP] ]
    matrix = pair_confusion_matrix(labels_true, labels_pred)
    tn, fp = matrix[0]
    fn, tp = matrix[1]

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1_score = (
        2 * (precision * recall) / (precision + recall)
        if (precision + recall) > 0
        else 0
    )

    # --- Confusion matrix heatmap ---
    plt.figure(figsize=(6, 5))
    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Diff Cluster", "Same Cluster"],
        yticklabels=["Diff Entity", "Same Entity"],
    )

    plt.title("Pairwise Co-Clustering Confusion Matrix")
    plt.xlabel("Prediction")
    plt.ylabel("Ground Truth")
    # plt.show()

    if len(filename_out) > 0:
        # Save figure to disk
        plt.savefig(filename_out, bbox_inches="tight")
    plt.close()

    return {
        "Pairwise Precision": precision,
        "Pairwise Recall": recall,
        "Pairwise F1-score": f1_score,
        "Adjusted Rand Index": ari,
        "Normalized Mutual Info": nmi,
        "Homogeneity": homogeneity,
        "Completeness": completeness,
        "V-measure": v_measure,
    }
