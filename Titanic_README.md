# Titanic Survival Prediction — Stacking Ensemble

A machine learning classification project for the Kaggle Titanic competition. The workflow includes exploratory data analysis, feature engineering, preprocessing, broad model screening, cross-validation, hyperparameter tuning, ensemble learning, and Kaggle submission.

## Project Objective

Predict whether a passenger survived (`Survived`) using the Titanic competition data.

## Dataset

- Training rows: 891
- Original columns: 12
- Target: `Survived`
- Missing `Age`: 177 (~19.87%)
- Missing `Cabin`: 687 (~77.10%)
- Missing `Embarked`: 2 (~0.22%)

## EDA & Feature Decisions

- `Sex` showed a strong relationship with survival.
- `Pclass` was important; higher passenger class was associated with better survival.
- Higher `Fare` values were associated with better survival, although it overlaps with `Pclass`.
- `Embarked` showed different survival distributions across ports.
- `SibSp` and `Parch` showed related family patterns.
- `FamilySize = SibSp + Parch + 1` was created.
- Passenger titles were extracted from `Name`: `Mr`, `Mrs`, `Miss`, `Master`, with uncommon titles grouped as `Rare`.
- `Mlle -> Miss`, `Ms -> Miss`, `Mme -> Mrs`.
- Original `Name` was removed after title extraction.
- `Cabin` was removed because ~77% was missing.
- `Ticket` was removed because it contained 681 unique values among 891 observations.
- `PassengerId` was excluded from model features but retained for Kaggle submission.

## Preprocessing

Scikit-learn `Pipeline` and `ColumnTransformer` were used.

Numerical features: `Pclass`, `Age`, `SibSp`, `Parch`, `Fare`, `FamilySize`.

Categorical features: `Sex`, `Embarked`, `Title`.

- Numerical missing values: median imputation
- Categorical missing values: most-frequent imputation
- Categorical features: One-Hot Encoding
- Unknown categories: `handle_unknown="ignore"`

## Initial Model Screening

LazyPredict was used for broad model screening.

| Model | Accuracy | ROC-AUC |
|---|---:|---:|
| Linear Discriminant Analysis | 0.8715 | 0.9128 |
| Ridge Classifier | 0.8715 | 0.9126 |
| Logistic Regression | 0.8659 | 0.9134 |
| Linear SVC | 0.8659 | 0.9141 |
| AdaBoost | 0.8547 | 0.9052 |
| Random Forest | 0.8380 | 0.9053 |
| XGBoost | 0.8380 | 0.8997 |

LightGBM was evaluated separately.

Default LightGBM: Accuracy 0.8492, Precision 0.8000, Recall 0.8116, F1 0.8058, ROC-AUC 0.9041.

## LightGBM Tuning

RandomizedSearchCV with 5-fold stratified CV was used.

Best parameters: `subsample=0.8`, `reg_lambda=1.0`, `reg_alpha=1.0`, `num_leaves=20`, `n_estimators=300`, `min_child_samples=40`, `max_depth=8`, `learning_rate=0.2`, `colsample_bytree=0.7`.

Tuned validation: Accuracy 0.8603, Precision 0.8056, Recall 0.8406, F1 0.8227, ROC-AUC 0.9128. Best tuning CV Accuracy: 0.8385.

## Cross-Validation Comparison

| Model | Mean CV Accuracy | Std |
|---|---:|---:|
| Tuned LightGBM | 0.8283 | 0.0348 |
| Linear SVC | 0.8249 | 0.0292 |
| LDA | 0.8249 | 0.0268 |
| Ridge Classifier | 0.8249 | 0.0268 |
| Logistic Regression | 0.8238 | 0.0307 |

Further tuning: Linear SVC `C=0.1` -> CV Accuracy 0.8272. LDA `solver="svd"` -> CV Accuracy 0.8249.

## Ensemble Learning

### Stacking

Base models: Tuned LightGBM, Tuned Linear SVC, LDA. Final estimator: Logistic Regression.

5-fold CV Mean Accuracy: **0.8407**; Std: **0.0344**.

### Hard Voting

Same base models. Mean CV Accuracy: **0.8294**; Std: **0.0241**.

Stacking achieved the strongest mean internal CV accuracy and was selected for the first final submission.

## Kaggle Submission

The Stacking model was retrained on all 891 labeled passengers and used to predict 418 competition test passengers.

Submission checks: shape `(418, 2)`, no missing values, no duplicate Passenger IDs, 264 predicted non-survivors and 154 predicted survivors.

Kaggle public leaderboard score: **0.76555**.

This README intentionally documents the workflow up to the first Stacking submission, before the later standalone LightGBM submission experiment.

## Technologies

Python, Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn, LazyPredict, LightGBM, XGBoost, Jupyter Notebook, Kaggle.

## Key Takeaway

A single validation split was not sufficient for reliable model selection. Cross-validation changed the ranking, and Stacking produced the strongest internal mean CV accuracy. The gap between internal CV performance and the Kaggle leaderboard score also demonstrates the importance of generalization to truly unseen data.
