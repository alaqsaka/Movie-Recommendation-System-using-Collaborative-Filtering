# Movie Recommendation System

A collaborative filtering-based movie recommendation system built using TensorFlow and the MovieLens 100K dataset.

## Overview

This project implements a matrix factorization model to predict user movie preferences and generate personalized recommendations. The model learns latent embeddings for users and movies, then uses similarity measures to recommend relevant films.

## Dataset

- **Source**: [MovieLens 100K](https://grouplens.org/datasets/movielens/100k/)
- **Users**: 943
- **Movies**: 1,682
- **Ratings**: 100,000

## Model Architecture

The recommendation system uses **Collaborative Filtering** with matrix factorization:

```
Rating Prediction = User Embedding · Movie Embedding^T
```

### Key Components:
- **User Embeddings**: 30-dimensional vectors representing user preferences
- **Movie Embeddings**: 30-dimensional vectors representing movie characteristics
- **L2 Regularization**: Prevents overfitting (λ = 0.001)
- **Loss Function**: Mean Squared Error (MSE)

### Similarity Measures:
- **Dot Product**: Measures raw similarity between vectors
- **Cosine Similarity**: Normalized similarity (range -1 to 1)

## Requirements

```
Python 3.x
numpy
pandas
tensorflow==1.x
altair
matplotlib
scikit-learn
```

## Installation

```bash
pip install numpy pandas tensorflow==1.15.0 altair matplotlib sklearn
```

## Usage

1. Open the notebook in Jupyter or Google Colab:
```bash
jupyter notebook movielens-collaborative-filtering.ipynb
```

2. Run cells sequentially to:
   - Download and load the dataset
   - Explore data distributions
   - Train the collaborative filtering model
   - Generate movie recommendations
   - Find similar movies

### Generate Recommendations

```python
# For a specific user
user_recommendations(model, measure=DOT, k=5)

# Find similar movies
movie_neighbors(model, "Star Wars", measure=COSINE, k=5)
```

## Results

### Sample Recommendations for User 942:
| Movie | Genre |
|-------|-------|
| Toy Story (1995) | Animation-Children-Comedy |
| Die Hard (1988) | Action-Thriller |

### Similar Movies to "Star Wars":
| Movie | Similarity Score |
|-------|-----------------|
| Return of the Jedi | 0.970 |
| Raiders of the Lost Ark | 0.948 |
| Godfather, The | 0.945 |

## Files

- `movielens-collaborative-filtering.ipynb`: Main notebook with complete implementation
- `README.md`: Project documentation

## Future Improvements

- Add user and movie bias terms
- Implement Neural Collaborative Filtering
- Use TensorFlow Recommenders (TF-RS) library
- Add more evaluation metrics (Precision@K, Recall@K)
- Implement cross-validation

## License

This project uses the MovieLens dataset which is available for non-commercial use.
