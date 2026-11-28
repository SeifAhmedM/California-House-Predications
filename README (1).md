# California House Price Prediction

A regression project that predicts the median house value of California districts from census data, built step by step: exploratory analysis, a naive baseline, a linear model, tree-based models, hyperparameter tuning, error analysis, and a single final evaluation on a held-out test set.

**Final result:** Gradient Boosting reaches **RMSE = 0.459** (about $46k) and **R² = 0.85** on the test set, compared with RMSE = 1.17 for the baseline and 0.74 for Linear Regression.

---

## Dataset

[California Housing](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.fetch_california_housing.html), loaded directly from scikit-learn.

- 20,640 rows, where each row is a census block group (a district), not a single house
- 8 numeric features, no missing values

| Feature | Meaning |
|---|---|
| `MedInc` | Median household income (tens of thousands of dollars) |
| `HouseAge` | Median house age |
| `AveRooms` | Average number of rooms per household |
| `AveBedrms` | Average number of bedrooms per household |
| `Population` | District population |
| `AveOccup` | Average household size |
| `Latitude`, `Longitude` | Location |
| **`MedHouseVal`** | **Target:** median house value (units of $100,000) |

---

## Workflow

1. **EDA:** distributions, correlation matrix, and a latitude/longitude map colored by price.
2. **Split:** 60% train / 20% validation / 20% test (`random_state=42`), done before any scaling to avoid data leakage.
3. **Baseline:** always predict the training mean.
4. **Linear Regression** on standardized features (scaler fitted on the training set only).
5. **Random Forest** and **Gradient Boosting** (`HistGradientBoostingRegressor`) on the raw features.
6. **Hyperparameter tuning** of Gradient Boosting on the validation set (learning rate, number of leaves).
7. **Error analysis** on the validation set.
8. **Final evaluation** of the chosen models on the test set, run once, after all decisions were made.

---

## Results

### Validation set (used for model selection)

| Model | Val RMSE | Val R² | Train RMSE |
|---|---|---|---|
| Baseline (mean) | 1.1425 | -0.00 | n/a |
| Linear Regression | 0.7298 | 0.59 | n/a |
| Random Forest | 0.5163 | 0.80 | 0.1931 |
| Gradient Boosting (default) | 0.4744 | 0.83 | 0.3863 |
| **Gradient Boosting (tuned)** | **0.4599** | **0.84** | 0.3399 |

Best tuned settings: `learning_rate=0.1`, `max_leaf_nodes=31`, `max_iter=400`, `min_samples_leaf=50`, `l2_regularization=10`.

### Test set (evaluated once)

| Model | Test RMSE | Test MAE | Test R² |
|---|---|---|---|
| Baseline (mean) | 1.1715 | 0.9230 | -0.00 |
| Linear Regression | 0.7447 | 0.5338 | 0.60 |
| **Gradient Boosting (tuned)** | **0.4587** | **0.3043** | **0.85** |

The test RMSE (0.4587) is very close to the validation RMSE (0.4599), which suggests the model generalizes well and was not overfit to the validation set during tuning.

---

## Key findings

- **Linear to trees was the big jump.** Validation RMSE went from 0.73 (Linear) to about 0.47 (trees). Tuning added only a small further gain (0.4744 to 0.4599).
- **Random Forest overfits clearly.** Train RMSE is 0.19 versus 0.52 on validation. Gradient Boosting with regularization has a much smaller gap (0.34 versus 0.46).
- **The target is capped at about 5.0 ($500k).** Districts above that value are all recorded as the same number (around 5% of the data). On the validation set the tuned model's RMSE is **0.85 on these capped rows** versus **0.43 on the rest**, so it is noticeably less accurate for the most expensive districts, partly because the true prices are hidden by the cap.
- **Income matters most.** `MedInc` has the strongest correlation with price (about 0.69), and location (latitude/longitude) shows a clear coastal price pattern on the map.

---

## Limitations and possible next steps

- Model selection used a single train/validation split rather than cross-validation, so small differences between configurations (for example, 0.4599 versus 0.4630) are within noise.
- Only a small hyperparameter grid (6 combinations) was searched.
- No feature engineering was tried (for example, ratio features such as rooms per person, or distance to major cities).
- The capped target could be handled explicitly instead of treated as a normal value.
- Feature importance was not analyzed for the final model.

---

## Run it yourself

The notebook runs end to end in Google Colab with no extra setup, since the data comes from scikit-learn.

```bash
pip install numpy pandas matplotlib seaborn scikit-learn
jupyter notebook california_housing_prediction.ipynb
```

## Files

- `california_housing_prediction.ipynb`: full analysis and modeling
- `README.md`: this file
