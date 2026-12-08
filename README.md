# FIFA Player Rating Prediction (and a leakage catch)

Predicts a player's **Overall** rating from attributes in the public FIFA 19 player dataset (**18,207 players**, about 90 columns). Supervised machine learning assignment, Hult International Business School (Fall 2025).

## What I did
1. **EDA and cleaning**: histograms, a correlation heatmap, multivariate plots, imputation, and dropping features correlated above 0.95.
2. **Feature selection with three methods**: SelectKBest (F-test), LASSO, and random-forest importance.
3. **Caught a leak**: all three methods ranked `Unnamed: 0`, the row number, as a top predictor. The file is sorted by rating, so the row number encodes the answer. I dropped it before modeling.
4. **Modeling** on 11 selected features (Potential, Reactions, Value, Wage, Composure, Age, Special, Ball Control, Short Passing, Vision, Positioning) with an 80/20 split and scaling.

## Results (test set, 3,632 players)

| Model | RMSE | R² |
|---|---|---|
| Linear regression | 1.96 | 0.92 |
| Lasso (alpha 0.01) | 1.96 | 0.92 |
| SVR (linear kernel) | 1.97 | 0.92 |
| KNN (k = 5) | 1.39 | 0.96 |
| Gradient boosting | 0.81 | 0.99 |
| Decision tree | 0.79 | 0.99 |
| **Random forest** | **0.53** | **0.99** |

Tree models beat linear ones because the rating depends on attributes in a non-linear, position-dependent way.

## Caveat
`Special` and `Potential` are themselves derived from the same attributes as `Overall`, so part of the very high R² comes from that overlap. A stricter version would keep only raw skill attributes.

## Run it
Open the notebook in Colab and upload the FIFA 19 `data.csv` from Kaggle (renamed `kl.csv` in the notebook).

**Stack:** Python, pandas, scikit-learn, seaborn
