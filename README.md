# E-Commerce Recommendation System

A notebook-based exploration of fashion product recommendations using Collaborative Filtering (SVD) and Content-Based Filtering (TF-IDF + cosine similarity). Developed as a Data Science internship project at PRP Technologies.

## Project status

- Data preparation and exploratory analysis: implemented.
- Collaborative Filtering with SVD, GridSearchCV, and 5-fold cross-validation: implemented.
- Content-Based Filtering using TF-IDF and cosine similarity: implemented.
- Hybrid ranking: prototype implemented; requires stronger evaluation before production use.
- Cold-start fallback: basic handling implemented.

## Dataset

The notebook uses `fashion_products.csv`, containing 1,000 rows and 9 columns: `user_id`, `product_id`, `product_name`, `brand`, `category`, `price`, `rating`, `color`, and `size`. The inspected dataset has 100 unique users, 1,000 unique product IDs, 3 categories, 5 brands, no missing values, and no duplicate rows.

**Important limitation:** Each product ID occurs once, so each product has only one recorded user-rating row. This limits the strength of item-level Collaborative Filtering signals. The dataset should not be represented as a large history of repeated user-product interactions.

## Methods

### 1. Data preparation and EDA

- Check data types, missing values, and duplicate rows.
- Standardize column names.
- Validate positive prices and ratings in the 1–5 range.
- Create Min-Max scaled copies (`price_scaled`, `rating_scaled`) while retaining original price and rating values.
- Explore numerical distributions, categories, brands, user interactions, and a correlation heatmap.

### 2. Collaborative Filtering

The notebook uses the Surprise `SVD` algorithm with `user_id`, `product_id`, and `rating`. GridSearchCV searches the following parameter values:

```python
param_grid = {
    "n_factors": [50, 100, 150],
    "n_epochs": [10, 20, 30],
    "lr_all": [0.002, 0.005, 0.01],
    "reg_all": [0.02, 0.05, 0.1],
}
```

Best configuration recorded in the notebook:

```python
{
    "n_factors": 50,
    "n_epochs": 10,
    "lr_all": 0.002,
    "reg_all": 0.1,
}
```

Recorded evaluation results:

| Evaluation | RMSE | MAE |
|---|---:|---:|
| Initial SVD, 5-fold CV | 0.2942 | 0.2524 |
| Tuned SVD, 5-fold CV | 0.2890 | 0.2485 |
| Best GridSearchCV RMSE | 0.28933 | — |

After cross-validation, the notebook explicitly fits the selected SVD model on the full training data before using it for predictions and saving `best_svd_model.pkl`.

### 3. Content-Based Filtering

Product text is assembled from `product_name`, `brand`, `category`, and `color`. `TfidfVectorizer` converts these features into vectors, and cosine similarity ranks products with similar metadata. The input product is excluded from its own recommendations.

### 4. Hybrid recommendation prototype

The hybrid function combines normalized SVD predictions and content-similarity scores:

\[
H = lpha \cdot CF_{norm} + (1-\alpha) \cdot CBF_{norm}
\]

`alpha` controls the weight assigned to Collaborative Filtering. The function excludes products already seen by the user and the seed product. This is a prototype ranking approach and has not been validated as a production-quality recommender.

### 5. Cold-start handling

- Unknown user and unknown product: use a basic top-rated fallback.
- Unknown user and known product: use Content-Based Filtering.
- Known user and unknown product: use Collaborative Filtering.
- Known user and known product: use the hybrid ranking prototype.

The all-new fallback is rating-based, not a true popularity measure: each product appears only once in this dataset.

## Repository structure

```text
E-Commerce-Recommendation-System/
├── EComm_RecSys_Cleaned.ipynb
├── dataset/
│   └── fashion_products.csv   # add only if redistribution is permitted
├── README.md
└── requirements.txt
```

The notebook saves `best_svd_model.pkl` when the model-training cell is run.

## Setup and run

### Install dependencies

```bash
pip install -r requirements.txt
```

### Run the notebook

1. Open `EComm_RecSys_Cleaned.ipynb` in Google Colab or Jupyter.
2. Make the dataset available at the path configured in the notebook, or update `file_path` to your local CSV location.
3. Run the cells in order.
4. The notebook trains and saves the fitted SVD model as `best_svd_model.pkl`.

The notebook currently contains a Google Colab Drive mount cell. For local Jupyter use, replace the Drive path with the location of your CSV file.

## Evaluation notes

RMSE and MAE report rating-prediction error under the notebook's 5-fold cross-validation setup. A valid Precision@K evaluation requires a held-out set of relevant products for each user. The notebook includes the metric function but does not claim a measured Precision@K result from fabricated ground truth.

## Future improvements

- Obtain richer interaction data with multiple user-product events per product.
- Create a user-wise train/test split and evaluate ranking metrics such as Precision@K, Recall@K, and NDCG.
- Tune and validate the hybrid weighting strategy on held-out data.
- Improve cold-start handling with a defensible popularity baseline and richer product metadata.
- Add an interactive interface and recommendation API.

## Internship details

- **Organization:** PRP Technologies
- **Domain:** Data Science
- **Project:** Recommendation System for E-Commerce
- **Duration:** February 2025 – April 2025

## Author

**Vrinda Kharadi**  
B.E. Information Technology, L.D. College of Engineering, Ahmedabad
