# Anime Recommendation System

An ensemble recommendation system for anime, combining multiple recommendation strategies to provide personalized suggestions.

**Team ML-Anime**: Tiancheng Chen & Tianyi Wang

## Table of Contents

- [Overview](#overview)
- [Project Structure](#project-structure)
- [Data](#data)
- [Recommendation Algorithms](#recommendation-algorithms)
- [Installation](#installation)
- [Usage](#usage)
- [File Descriptions](#file-descriptions)

## Overview

This project implements an ensemble anime recommendation system that combines three different recommendation approaches:

1. **Content-Based Filtering** - Recommends anime similar to what users have liked based on genre and type features
2. **Collaborative Filtering** - Uses matrix factorization to predict user preferences from rating patterns
3. **Association Rules** - Discovers patterns of anime that are frequently liked together using FP-Growth

The system handles both existing users (with rating history) and new users (cold start problem) by dynamically selecting the appropriate strategy.

## Project Structure

```
.
├── data/                           # Data processing module
│   ├── __init__.py
│   ├── helper_func.py             # Utility functions for ID mapping and data retrieval
│   ├── rating_matrix.py           # Rating matrix generation
│   ├── save_dict.py               # ID mapping dictionary generation
│   ├── top_anime.py               # Top anime extraction
│   ├── anime.csv                  # Anime metadata
│   └── mapping/                   # Pre-computed ID mappings
│
├── model/                          # Recommendation algorithms
│   ├── __init__.py
│   ├── content_based.py           # Content-based feature extraction
│   ├── content_based_recommendation.py  # Content-based recommendations
│   ├── tensorflow_mf.py           # Matrix factorization with TensorFlow
│   ├── surprise_nmf.py            # Collaborative filtering (SVD, NMF, KNN)
│   └── fp_growth.py               # Association rule mining
│
├── ensemble_model.py              # Main ensemble recommendation system
├── api/                           # REST API (Node.js)
├── web/                           # Web frontend
└── README.md
```

## Data

The dataset is from [Kaggle's Anime Recommendations Database](https://www.kaggle.com/CooperUnion/anime-recommendations-database).

### Dataset Components

| File | Description |
|------|-------------|
| `anime.csv` | Metadata for 12,292 anime (name, type, genre, etc.) |
| `rating.csv` | 7+ million user ratings (scale: 1-10, -1 = missing) |

> **Note**: Due to file size limitations, the rating file is not included in this repository.

## Recommendation Algorithms

### 1. Content-Based Filtering

- Vectorizes anime based on **genre** and **type** attributes
- Uses **cosine similarity** to find similar anime
- Recommends anime with similar characteristics to user's favorites

### 2. Collaborative Filtering

Multiple algorithms implemented and evaluated:

| Algorithm | Library | Description |
|-----------|---------|-------------|
| SVD | scikit-surprise | Singular Value Decomposition |
| NMF | scikit-surprise | Non-negative Matrix Factorization |
| KNN | scikit-surprise | K-Nearest Neighbors |
| Funk MF | TensorFlow | Funk's Matrix Factorization |
| Regularized MF | TensorFlow | MF with L2 regularization |

### 3. Association Rules (FP-Growth)

- Discovers frequent patterns of anime liked together
- Generates association rules with configurable support and confidence
- Used for new user recommendations (cold start)

## Installation

### Prerequisites

- Python 3.8+
- Node.js 16+ (for API and web app)

### Python Dependencies

```bash
pip install numpy pandas scikit-learn tensorflow scikit-surprise pyfpgrowth
```

### Node.js Dependencies

```bash
cd api && pnpm install
cd ../web && pnpm install
```

## Usage

### Running the Ensemble Recommender

```bash
python ensemble_model.py
```

The system will:
1. Prompt for your user ID
2. Check if you're an existing user or new user
3. Generate personalized recommendations using the appropriate strategy

### Training Models

#### Generate Rating Matrix
```bash
python data/rating_matrix.py
```

#### Generate ID Mappings
```bash
python data/save_dict.py
```

#### Extract Content Features
```bash
python model/content_based.py
```

#### Train Matrix Factorization Model
```bash
python model/tensorflow_mf.py
```

#### Generate Association Rules
```bash
python model/fp_growth.py
```

#### Evaluate Collaborative Filtering Algorithms
```bash
python model/surprise_nmf.py
```

## File Descriptions

### Data Module (`data/`)

| File | Purpose |
|------|---------|
| `helper_func.py` | ID mapping utilities, anime name lookup, user preference retrieval |
| `rating_matrix.py` | Converts raw ratings to user-item matrix |
| `save_dict.py` | Creates bidirectional ID mappings |

### Model Module (`model/`)

| File | Purpose |
|------|---------|
| `content_based.py` | Extracts genre/type features, builds anime attribute matrix |
| `content_based_recommendation.py` | Generates content-based recommendations |
| `tensorflow_mf.py` | Trains Funk MF and Regularized MF models |
| `surprise_nmf.py` | Evaluates SVD, NMF, KNN using cross-validation |
| `fp_growth.py` | Mines association rules from high-rated anime patterns |

### Output Files

| File | Generated By | Description |
|------|--------------|-------------|
| `rating_matrix1000000.npy` | `rating_matrix.py` | User-item rating matrix |
| `anime_attribute.npy` | `content_based.py` | Anime feature vectors |
| `BestMFModel.npy` | `tensorflow_mf.py` | Best MF model predictions |
| `ruleBase.pkl` | `fp_growth.py` | Association rules dictionary |
| `*_old_to_new.pkl` | `save_dict.py` | Original ID to index mapping |
| `*_new_to_old.npy` | `save_dict.py` | Index to original ID mapping |

## License

See [LICENSE](LICENSE) for details.
