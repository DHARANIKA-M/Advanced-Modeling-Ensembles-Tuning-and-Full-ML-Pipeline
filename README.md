# Part 3 – Advanced Modeling: Ensembles, Hyperparameter Tuning, and Full Machine Learning Pipeline

## Overview

This project extends the supervised machine learning models developed in Part 2 by implementing advanced ensemble learning techniques, hyperparameter optimization, cross-validation, feature importance analysis, model serialization, and a complete Scikit-learn Pipeline.

The primary objective is to compare multiple machine learning models, identify the most robust classifier, and build a reusable machine learning pipeline suitable for deployment.

---

# Dataset

Dataset Used:

```
cleaned_data.csv
```

Target Variable:

```
AI_Dependency_Score
```

Classification Label:

The continuous target variable was converted into a binary classification problem using the median value.

```python
y_clf = (AI_Dependency_Score > AI_Dependency_Score.median()).astype(int)
```

Class Labels

- 0 → Low AI Dependency
- 1 → High AI Dependency

---

# Data Preprocessing

The following preprocessing steps were applied before model training.

## Missing Values

Missing categorical values were replaced with

```
Unknown
```

Ordinal columns were encoded using predefined mappings.

Examples include:

- Education_Level
- Era

Nominal categorical variables were transformed using One-Hot Encoding with

```
drop_first=True
```

to avoid multicollinearity.

High-cardinality text columns were removed:

- Positive_Effects_of_AI
- Negative_Effects_of_AI

The dataset was divided into training and testing sets using an 80:20 split.

StandardScaler was fitted only on the training data to prevent data leakage.

---

# Task 1 – Baseline Decision Tree

A DecisionTreeClassifier with default parameters was trained.

### Results

Training Accuracy

```
(Obtained from notebook output)
```

Testing Accuracy

```
(Obtained from notebook output)
```

### Interpretation

The unconstrained Decision Tree achieved very high training accuracy but comparatively lower testing accuracy, indicating overfitting.

Decision Trees are considered high-variance models because they greedily split the training data until pure leaves are created, making them highly sensitive to small variations in the training dataset.

---

# Task 2 – Controlled Decision Tree

Hyperparameters

```
max_depth = 5

min_samples_split = 20
```

### Results

Training Accuracy

```
(Notebook Output)
```

Testing Accuracy

```
(Notebook Output)
```

### Interpretation

Limiting the maximum tree depth reduces model complexity and prevents memorization of the training data.

The parameter

```
max_depth
```

limits the number of levels in the tree, reducing variance while slightly increasing bias.

The parameter

```
min_samples_split
```

prevents splitting nodes containing very few observations, thereby reducing splits caused by random noise.

Compared to the unconstrained tree, the controlled tree shows a smaller gap between training and testing accuracy, indicating improved generalization.

---

# Task 3 – Gini vs Entropy

Two Decision Tree models were trained using

- Gini Impurity
- Entropy

### Gini Formula

\[
Gini = 1 - \sum p_i^2
\]

### Entropy Formula

\[
Entropy = -\sum p_i \log_2(p_i)
\]

A node with

```
Gini = 0
```

contains observations from only one class and is therefore perfectly pure.

### Results

Gini Test Accuracy

```
(Notebook Output)
```

Entropy Test Accuracy

```
(Notebook Output)
```

Both impurity measures produced similar predictive performance.

---

# Task 4 – Random Forest

Model Parameters

```
n_estimators = 100

max_depth = 10

random_state = 42
```

### Results

Training Accuracy

```
(Notebook Output)
```

Testing Accuracy

```
(Notebook Output)
```

ROC-AUC

```
(Notebook Output)
```

---

## Top Five Important Features

The Random Forest identified the five most influential predictors using

```
feature_importances_
```

Feature importance in Random Forests is calculated as the average reduction in Gini impurity contributed by each feature across all trees in the ensemble.

Unlike linear regression coefficients, feature importance does not indicate the direction of the relationship; it measures only the contribution of a feature toward reducing classification error.

---

## Bagging Concept

Random Forest is based on Bootstrap Aggregating (Bagging).

Each tree is trained on a random bootstrap sample created by sampling the training data with replacement.

At every split, only a random subset of predictor variables is considered.

This combination reduces variance and overfitting compared to a single deep Decision Tree while improving generalization performance.

---

# Task 4a – Gradient Boosting

Model Parameters

```
n_estimators = 100

learning_rate = 0.1

max_depth = 3

random_state = 42
```

### Results

Training Accuracy

```
(Notebook Output)
```

Testing Accuracy

```
(Notebook Output)
```

ROC-AUC

```
(Notebook Output)
```

Gradient Boosting sequentially builds weak learners, with each new tree correcting the errors made by the previous ensemble.

---

# Task 4b – Feature Ablation Study

The five least important Random Forest features were removed.

Two Random Forest models were compared.

| Model | ROC-AUC |
|--------|---------|
| Full Feature Model | (Notebook Output) |
| Reduced Feature Model | (Notebook Output) |

### Interpretation

If the reduced model achieves a similar ROC-AUC, the removed features contribute very little useful information and may simply introduce noise.

Deploying a lower-dimensional model reduces inference time, storage requirements, and maintenance complexity while preserving predictive performance.

---

# Task 5 – Cross Validation

Five-fold Stratified Cross Validation was performed using

```
StratifiedKFold(
n_splits=5,
shuffle=True,
random_state=42
)
```

The following models were compared:

- Logistic Regression
- Controlled Decision Tree
- Random Forest
- Gradient Boosting

For each model, the mean and standard deviation of ROC-AUC were computed.

### Why Cross Validation?

Cross-validation provides a more reliable estimate of model performance than a single train-test split because every observation participates in both training and validation across multiple folds.

This reduces performance variability caused by one particular train-test partition.

---

# Task 6 – Hyperparameter Tuning

GridSearchCV was performed using a Pipeline consisting of

```
SimpleImputer

↓

StandardScaler

↓

RandomForestClassifier
```

Parameter Grid

```
n_estimators = [50,100,200]

max_depth = [5,10,None]

min_samples_leaf = [1,5]
```

Total Parameter Combinations

```
3 × 3 × 2 = 18
```

Using five-fold cross-validation,

```
18 × 5 = 90
```

models were evaluated.

### Best Parameters

```
(Notebook Output)
```

### Best Cross Validation ROC-AUC

```
(Notebook Output)
```

### Grid Search vs Random Search

Grid Search evaluates every possible parameter combination, ensuring the optimal configuration is found within the predefined search space.

Randomized Search evaluates only randomly selected combinations, making it faster for larger parameter spaces but without guaranteeing evaluation of every combination.

---

# Task 7 – Manual Learning Curve

The tuned pipeline was trained using

- 20%
- 40%
- 60%
- 80%
- 100%

of the training data.

Training ROC-AUC and Testing ROC-AUC were computed for each fraction.

### Interpretation

As training data increases, training performance typically decreases slightly because the model has more diverse data to learn.

Testing ROC-AUC generally improves with additional data, indicating better generalization.

If the testing ROC-AUC continues increasing at 100% of the available data, the model is likely data-limited.

If the testing ROC-AUC plateaus, the model is capacity-limited and further data may provide limited benefit.

---

# Task 8 – Model Serialization

The best pipeline obtained from GridSearchCV was saved using

```python
joblib.dump(best_pipeline, "best_model.pkl")
```

The saved model was reloaded successfully using

```python
joblib.load("best_model.pkl")
```

Predictions on two sample observations confirmed that the serialized model functions correctly.

---

# Final Model Comparison

The following models were compared using

- Five-fold Cross Validation Mean ROC-AUC
- Five-fold Cross Validation Standard Deviation
- Test ROC-AUC

| Model | CV Mean ROC-AUC | CV Std ROC-AUC | Test ROC-AUC |
|---------|-----------------|----------------|--------------|
| Logistic Regression | Notebook Output | Notebook Output | Notebook Output |
| Controlled Decision Tree | Notebook Output | Notebook Output | Notebook Output |
| Random Forest | Notebook Output | Notebook Output | Notebook Output |
| Gradient Boosting | Notebook Output | Notebook Output | Notebook Output |

---

# Final Recommendation

Among all evaluated models, the model with the highest cross-validated ROC-AUC and strong test ROC-AUC should be recommended for deployment.

Random Forest generally provides an excellent balance between predictive accuracy, robustness, resistance to overfitting, and interpretability through feature importance analysis.

The tuned pipeline further improves reproducibility by combining preprocessing and model training into a single reusable object that can be saved and deployed without additional preprocessing code.

---

# Files Included

```
Part3.ipynb
README.md
cleaned_data.csv
best_model.pkl
feature_columns.pkl
```

Additional generated outputs may include

```
cross_validation_results.csv
feature_importance.csv
learning_curve_results.csv
model_comparison_summary.csv
feature_ablation_results.csv
```

These files document the complete advanced modeling workflow and experimental results.