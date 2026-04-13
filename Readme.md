# DSS5104 Recommender Systems Project

## Project Overview

This project implements a Neural Collaborative Filtering (NCF) pipeline for recommendation on two datasets:

- **MovieLens 1M**
- **Last.fm HetRec 2011 2K**

The main model used in this project is **NeuMF (Neural Matrix Factorization)**, which combines:

- a **GMF (Generalized Matrix Factorization)** branch
- an **MLP (Multi-Layer Perceptron)** branch

The project includes:

- dataset preprocessing
- train/validation/test split construction
- cold-start user identification
- negative sampling for implicit recommendation
- NeuMF model training
- Top-K ranking evaluation using:
  - **HR@10**
  - **NDCG@10**
  - **MAP@10**

---

## Project Structure

```text
project/
│
├── data/
│   ├── raw/
│   │   ├── ml-1m/
│   │   └── lastfm/
│   └── processed/
│       ├── ml1m/
│       └── lastfm/
│
├── src/
│   ├── preprocess_ml1m.py
│   ├── preprocess_lastfm.py
│   ├── model_ncf.py
│   ├── dataset.py
│   ├── train_ncf.py
│   └── evaluate_ranking.py
│
├── results/
│   ├── ml1m/
│   └── lastfm/
│
├── requirements.txt
└── README.md
```
some recording markdowns and redundant data are in recordings and redundant_data folders, which are not included in the above structure for simplicity.

## Datasets

### 1. MovieLens 1M

This project uses the MovieLens 1M ratings file in CSV format.

Expected input file:

```
data/raw/ml-1m/ratings.csv
```

Expected columns:

```
userId, movieId, rating, timestamp
```

Processing logic:

- keep only interactions with `rating >= 4`
- convert them into implicit positive feedback (`label = 1`)
- reindex users and items
- sort interactions by timestamp per user
- split per user into:
  - 80% train
  - 10% validation
  - 10% test
- define cold-start users as users with fewer than 5 training interactions

### 2. Last.fm HetRec 2011 2K

This project uses the following file:

```
data/raw/lastfm/user_artists.dat
```

Expected columns:

```
userID    artistID    weight
```

Processing logic:

- treat all `weight > 0` interactions as positive implicit feedback
- reindex users and items
- since no timestamp is available in `user_artists.dat`, apply a per-user pseudo split:
  - shuffle interactions with a fixed random seed
  - split into 80% train, 10% validation, 10% test
- define cold-start users as users with fewer than 5 training interactions

## Preprocessing

### Preprocess MovieLens 1M

Run from the project root directory:

```
python src/preprocess_ml1m.py
```

This will generate:

```
data/processed/ml1m/
├── ml1m_interactions.csv
├── ml1m_train.csv
├── ml1m_val.csv
├── ml1m_test.csv
├── ml1m_user_mapping.csv
├── ml1m_item_mapping.csv
└── ml1m_stats.txt
```

### Preprocess Last.fm

Run from the project root directory:

```
python src/preprocess_lastfm.py
```

This will generate:

```
data/processed/lastfm/
├── lastfm_interactions.csv
├── lastfm_train.csv
├── lastfm_val.csv
├── lastfm_test.csv
├── lastfm_user_mapping.csv
├── lastfm_item_mapping.csv
└── lastfm_stats.txt
```

## Model

The model implemented in this project is **NeuMF**, which contains:

- GMF branch
  - user embedding
  - item embedding
  - element-wise product
- MLP branch
  - user embedding
  - item embedding
  - concatenation
  - feed-forward neural network
- Fusion layer
  - concatenate GMF and MLP outputs
  - final prediction layer outputs one logit

The model is trained using:

- **binary implicit feedback**
- **negative sampling**
- **BCEWithLogitsLoss**

## Training

Training is handled by `src/train_ncf.py`.

### Train on MovieLens 1M

```
python -m src.train_ncf --dataset ml1m
```

### Train on Last.fm

```
python -m src.train_ncf --dataset lastfm
```

## Common Training Arguments

### Basic usage

```
python -m src.train_ncf --dataset ml1m --epochs 20
```

### Available arguments

- `--dataset`
   Choose dataset: `ml1m` or `lastfm`
- `--mf_dim`
   Embedding dimension for GMF branch
   Default: `32`
- `--mlp_layers`
   Hidden layer sizes for MLP branch
   Default: `64 32 16 8`
- `--dropout`
   Dropout rate used in MLP
   Default: `0.1`
- `--lr`
   Learning rate
   Default: `0.001`
- `--batch_size`
   Training batch size
   Default: `1024`
- `--epochs`
   Maximum number of training epochs
   Default: `20`
- `--num_neg`
   Number of negative samples per positive training instance
   Default: `4`
- `--eval_num_neg`
   Number of negative samples per positive instance during evaluation
   Default: `100`
- `--topk`
   Top-K cutoff for ranking metrics
   Default: `10`
- `--seed`
   Random seed
   Default: `42`
- `--cpu`
   Force CPU usage even if GPU is available

## Example Training Commands

### Default MovieLens training

```
python -m src.train_ncf --dataset ml1m --epochs 20
```

### Default Last.fm training

```
python -m src.train_ncf --dataset lastfm --epochs 20
```

## Evaluation Protocol

This project uses a **sampled Top-K ranking evaluation**.

For each positive validation/test interaction:

- keep the ground-truth item
- sample 100 negative items the user has not interacted with
- score all candidate items
- rank them by model score
- compute:
  - **HR@10**
  - **NDCG@10**
  - **MAP@10**

Metrics are reported for:

- **overall users**
- **warm users**
- **cold-start users**

### Important Notes

- **MovieLens 1M** uses a **temporal per-user split**, which is more realistic and more difficult
- **Last.fm** uses a **pseudo-random per-user split** because no timestamps are available in `user_artists.dat`
- therefore, results between the two datasets should not be compared without discussing the difference in evaluation difficulty

## Standalone Evaluation

After training, you can evaluate the saved best model separately.

### Evaluate MovieLens

```
python -m src.evaluate_ranking --dataset ml1m
```

### Evaluate Last.fm

```
python -m src.evaluate_ranking --dataset lastfm
```

This will save evaluation results under:

```
results/ml1m/
results/lastfm/
```

## Outputs

Training saves:

- best model checkpoint
- training history
- metrics summary

Typical outputs:

```
results/ml1m/ml1m_neumf_best.pt
results/ml1m/ml1m_neumf_history_*.json
results/ml1m/ml1m_neumf_metrics_*.json

results/lastfm/lastfm_neumf_best.pt
results/lastfm/lastfm_neumf_history_*.json
results/lastfm/lastfm_neumf_metrics_*.json
```

## Running on Google Colab

This project can also be run on Google Colab with GPU acceleration.

### Recommended workflow

1. Upload the whole project folder or zip file to Colab
2. Extract the project
3. Enable GPU:
   - `Runtime -> Change runtime type -> GPU`
4. Install dependencies:

```
pip install -r requirements.txt
```

5. Run training:

```
python -m src.train_ncf --dataset ml1m --epochs 20
python -m src.train_ncf --dataset lastfm --epochs 20
```

## Notes on Results

- Last.fm usually gives much higher ranking metrics than MovieLens in this project setup
- this is expected because:
  - Last.fm is implicit feedback
  - user interactions are relatively dense and consistent
  - pseudo-random split is easier than temporal split

Cold-start results should be interpreted cautiously because the number of cold users in the test set is very small in both datasets.

## Future Improvements

Possible future improvements include:

- popularity baseline
- matrix factorization baseline
- early stopping
- better hyperparameter tuning
- harder negative sampling
- full-ranking evaluation
- additional analysis of cold-start behavior