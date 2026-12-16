## Project Overview

This project implements an unsupervised **Entity Resolution (ER)** inference pipeline for transaction monitoring (TM). The pipeline uses IDF-weighted vector embeddings, approximate *k*-NN and graph clustering to group (or *map*) names that refer to the same entity together.

## Architecture

The codebase implements a three-stage ER inference pipeline (`name_matching/models/predict_unsupervised.py`):

1. **Name Pre-processing**
   - Strip numbers, punctuations, uppercasing
   - Collapse possible acronyms and segment concatenated words
   - Remove rows with empty names and deduplicate rows by pre-processed (standardized) names

2. **IDF-weighted Embeddings**
   - Compute IDF scores of all tokens in corpus (pre-processed names)
   - Compute IDF-weighted mean vector using `all-MiniLM-L6-v2` embeddings for all names
   - Perform L2-normalization on those vectors and store them in a lightweight FAISS index (vector store)

3. **Graph Clustering**
   - Use FAISS similarity search (approx. *k*-NN) to construct a graph given similarity threshold parameter
   - Detect connected components and communities on the graph using Louvain or Leiden method
   - *Canonical* name of each cluster is the name of the most 'central' node (degree centrality)

### Key Components

- **Configuration**: All paths, column names and keywords are centralized in `config/Config.ini`
- **Logging**: Uses `structlog` throughout, configured via CLI flags (`--silent`, `--human-readable`)
- **Entity Types**: Handles both "PERS" (person) and "ORGA" (organization) entities differently

## Common Commands

### Predict Model
```bash
python -m name_matching.models.predict_unsupervised --k-neighbors 20 --thresh 0.85 --human-readable
```
- Loads synthetic names and aliases (for evaluation)
- Performs unsupervised ER using graph clustering and eval the clusters
- Output: GraphML file in `artifacts/`, performance plots in `reports/figures/` and network visualization in `reports/networks/`
- `--thresh`: Threshold for FAISS similarity search

### CLI Options (All Scripts)
- `-s, --silent`: Enable `INFO` logging (default behavior, less verbose)
- `-hr, --human-readable`: Pretty-print classification report
- `-dt, --disable-tqdm`: Disable progress bars

## Installation

Install all dependencies:
```bash
pip install -r requirements.txt
```

Download the required `all-MiniLM-L6-v2` embedding model:
```bash
python -c "from sentence_transformers import SentenceTransformer; model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')"
```

## Important Implementation Details

### Name Standardization

Names are standardized using `utils.utils.preprocess_names()`:
- Convert to uppercase
- Remove special characters and punctuations
- Remove numbers and trim whitespaces
- Collapse acronyms (for example, `I B M Company` becomes `IBM Company`)

### Model Artifacts

All models and data stored in directories specified by Config.ini:
- `models/`: Trained model files
- `data/raw/`: Synthetic name lists
- `data/processed/`: Processed data (names)
- `reports/figures/`: ROC-AUC, PR curves, confusion matrix, etc.
- `reports/networks/`: Network visualization (HTML) file

### Evaluation Metrics

Synthetic test names are used for evaluation and standard clustering metrics are considered: Pairwise precision, recall, F1-score, ARI, etc.

## Running the Full Pipelines

### Automated Pipelines (Recommended)

Use the provided bash script to run the pipelines automatically:

```bash
# Run full inference pipeline with defaults:
./predict_pipeline.sh

# Customize parameters:
./predict_pipeline.sh --k-neighbors 20 --thresh 0.8 --resolution 10

# See all options:
./predict_pipeline.sh --help
```

The script provides:
- Color-coded output for easy progress tracking
- Prerequisite checks (Python, directories)
- Error handling and validation
- Progress summaries and file counts
- Total runtime reporting
- Ability to skip completed steps

### Manual Pipeline Execution

Execute steps individually in order:
```bash
# Predict the model
python -m name_matching.models.predict_unsupervised --k-neighbors 20 --thresh 0.85 --human-readable
```
