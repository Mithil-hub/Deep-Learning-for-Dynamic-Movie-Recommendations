# MovieLens-RecSys-Benchmark

Benchmarking three collaborative filtering architectures on MovieLens — Matrix Factorization, Neural Collaborative Filtering (NCF), and Deep Matrix Factorization (DMF).

![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?style=flat&logo=tensorflow&logoColor=white)
![Keras](https://img.shields.io/badge/Keras-D00000?style=flat&logo=keras&logoColor=white)
![Python](https://img.shields.io/badge/Python-3776AB?style=flat&logo=python&logoColor=white)

---

## Models

| Model | Architecture |
|---|---|
| **MF** | User + Item embeddings → dot product |
| **NCF** | GMF path + MLP path → concatenated output |
| **DMF** | Deep user tower + item tower → interaction layer |

---

## Results

| Model | RMSE | Precision | Recall | F1 | Accuracy |
|---|---|---|---|---|---|
| **DMF** | 0.8355 | 79.8% | 75.4% | 77.6% | 73.4% |

> Threshold: rating ≥ 3.5 classified as positive recommendation

---

## Dataset

[MovieLens](https://grouplens.org/datasets/movielens/) — `rating.csv` + `movie.csv`

Download and place in project root before running.

---

## Quick Start

```bash
pip install tensorflow keras scikit-learn pandas numpy
jupyter notebook movie_recommender_deepMF.ipynb
```

Run sections in order — MF → NCF → DMF — each section is independently executable.

---

## Stack

`Keras` · `TensorFlow` · `Scikit-learn` · `MovieLens` · `Embedding Layers` · `Neural Collaborative Filtering`
