# ==========================================================
# PART 3 (FINAL)
# Advanced Modeling — Ensembles, Tuning, and Full ML Pipeline
# ==========================================================

import os
import sys
import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score

# ==========================================================
# 1. Load Data and Preprocessing
# ==========================================================

df = pd.read_csv("cleaned_data.csv")
y_clf = (df["AI_Dependency_Score"] > df["AI_Dependency_Score"].median()).astype(int)
X = df.drop(columns=["AI_Dependency_Score", "Row_ID"])

# Handle missing categoricals
for col in X.select_dtypes(include=["object", "category"]).columns:
    X[col] = X[col].fillna("Unknown")

# Ordinal mappings
education_order = {
    "Primary": 1, "Secondary": 2, "Higher Secondary": 3,
    "Diploma": 4, "Undergraduate": 5, "Postgraduate": 6, "PhD/Research": 7
}
era_order = {
    "AI Emergence": 1, "AI Mainstream Adoption": 2, "Human-AI Collaboration Boom": 3,
    "Post-Singularity Transition": 4, "Symbiotic Intelligence Age": 5
}

if "Education_Level" in X.columns:
    X["Education_Level"] = X["Education_Level"].map(education_order)
    X["Education_Level"] = X["Education_Level"].fillna(X["Education_Level"].median())
if "Era" in X.columns:
    X["Era"] = X["Era"].map(era_order)
    X["Era"] = X["Era"].fillna(X["Era"].median())

X.drop(columns=["Positive_Effects_of_AI", "Negative_Effects_of_AI"], errors="ignore", inplace=True)

nominal_columns = ["Scenario", "Region", "Demographic_Group", "Profession", "AI_Tool_Category", "Outcome_Label"]
X = pd.get_dummies(X, columns=nominal_columns, drop_first=True, dtype="uint8")

X_train, X_test, y_train, y_test = train_test_split(
    X, y_clf, test_size=0.20, random_state=42
)

# Fit scaler for scaling-required models
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ==========================================================
# 2. Decision Tree Baseline (Unconstrained)
# ==========================================================

print("TASK 1: Baseline Decision Tree (Unconstrained)")
dt_unconstrained = DecisionTreeClassifier(random_state=42)
dt_unconstrained.fit(X_train_scaled, y_train)

dt_train_acc = accuracy_score(y_train, dt_unconstrained.predict(X_train_scaled))
dt_test_acc = accuracy_score(y_test, dt_unconstrained.predict(X_test_scaled))
print(f"Unconstrained Tree - Train Acc: {dt_train_acc:.4f}, Test Acc: {dt_test_acc:.4f}")

# ==========================================================
# 3. Controlled Decision Tree
# ==========================================================

print("\nTASK 2: Controlled Decision Tree (max_depth=5, min_samples_split=20)")
dt_controlled = DecisionTreeClassifier(max_depth=5, min_samples_split=20, random_state=42)
dt_controlled.fit(X_train_scaled, y_train)

dt_ctrl_train_acc = accuracy_score(y_train, dt_controlled.predict(X_train_scaled))
dt_ctrl_test_acc = accuracy_score(y_test, dt_controlled.predict(X_test_scaled))
print(f"Controlled Tree - Train Acc: {dt_ctrl_train_acc:.4f}, Test Acc: {dt_ctrl_test_acc:.4f}")

# ==========================================================
# Gini vs Entropy Comparison
# ==========================================================

print("\nTASK 3: Gini vs Entropy Comparison (max_depth=5)")
dt_gini = DecisionTreeClassifier(max_depth=5, criterion='gini', random_state=42)
dt_gini.fit(X_train_scaled, y_train)
dt_gini_test_acc = accuracy_score(y_test, dt_gini.predict(X_test_scaled))

dt_entropy = DecisionTreeClassifier(max_depth=5, criterion='entropy', random_state=42)
dt_entropy.fit(X_train_scaled, y_train)
dt_entropy_test_acc = accuracy_score(y_test, dt_entropy.predict(X_test_scaled))

print(f"Decision Tree (Gini) Test Acc   : {dt_gini_test_acc:.4f}")
print(f"Decision Tree (Entropy) Test Acc: {dt_entropy_test_acc:.4f}")

# ==========================================================
# Random Forest
# ==========================================================

print("\nTASK 4: Random Forest (n_estimators=100, max_depth=10)")
rf_model = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42)
rf_model.fit(X_train_scaled, y_train)

rf_train_acc = accuracy_score(y_train, rf_model.predict(X_train_scaled))
rf_test_acc = accuracy_score(y_test, rf_model.predict(X_test_scaled))
rf_test_auc = roc_auc_score(y_test, rf_model.predict_proba(X_test_scaled)[:, 1])

print(f"Random Forest - Train Acc: {rf_train_acc:.4f}, Test Acc: {rf_test_acc:.4f}, Test AUC: {rf_test_auc:.4f}")

# Retrieve Top 5 Feature Importances
importances = rf_model.feature_importances_
feat_importances = pd.DataFrame({
    'Feature': X.columns,
    'Importance': importances
}).sort_values(by='Importance', ascending=False)

print("\nTop 5 Features by Random Forest Importance:")
print(feat_importances.head(5))

# ==========================================================
# 4a. Gradient Boosting
# ==========================================================

print("\nTASK 4a: Gradient Boosting")
gb_model = GradientBoostingClassifier(n_estimators=100, learning_rate=0.1, max_depth=3, random_state=42)
gb_model.fit(X_train_scaled, y_train)

gb_train_acc = accuracy_score(y_train, gb_model.predict(X_train_scaled))
gb_test_acc = accuracy_score(y_test, gb_model.predict(X_test_scaled))
gb_test_auc = roc_auc_score(y_test, gb_model.predict_proba(X_test_scaled)[:, 1])

print(f"Gradient Boosting - Train Acc: {gb_train_acc:.4f}, Test Acc: {gb_test_acc:.4f}, Test AUC: {gb_test_auc:.4f}")

# ==========================================================
# 4b. Feature Ablation Study
# ==========================================================

print("\nTASK 4b: Feature Ablation Study")
lowest_5_features = feat_importances.tail(5)['Feature'].tolist()
print(f"5 Lowest Importance Features to Remove: {lowest_5_features}")

# Filter out features
feature_indices_to_keep = [i for i, col in enumerate(X.columns) if col not in lowest_5_features]
X_train_reduced = X_train_scaled[:, feature_indices_to_keep]
X_test_reduced = X_test_scaled[:, feature_indices_to_keep]

rf_reduced = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42)
rf_reduced.fit(X_train_reduced, y_train)
rf_reduced_auc = roc_auc_score(y_test, rf_reduced.predict_proba(X_test_reduced)[:, 1])

print(f"Full Feature RF Test AUC: {rf_test_auc:.4f}")
print(f"Reduced Feature RF Test AUC: {rf_reduced_auc:.4f}")

# ==========================================================
# 5. Cross-Validated Comparison (5-Fold Stratified CV)
# ==========================================================

print("\nTASK 5: Cross-Validated Comparison (5-Fold Stratified CV)")
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# Models to compare
lr_model_cv = LogisticRegression(random_state=42, max_iter=1000)
dt_ctrl_cv = DecisionTreeClassifier(max_depth=5, min_samples_split=20, random_state=42)
rf_cv = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42)
gb_cv = GradientBoostingClassifier(n_estimators=100, learning_rate=0.1, max_depth=3, random_state=42)

models = {
    "Logistic Regression": (lr_model_cv, X_train_scaled),
    "Controlled Decision Tree": (dt_ctrl_cv, X_train_scaled),
    "Random Forest": (rf_cv, X_train_scaled),
    "Gradient Boosting": (gb_cv, X_train_scaled)
}

cv_results = []
for name, (model, X_data) in models.items():
    scores = cross_val_score(model, X_data, y_train, cv=cv, scoring='roc_auc', n_jobs=-1)
    mean_auc = np.mean(scores)
    std_auc = np.std(scores)
    print(f"{name:<25} - CV Mean AUC: {mean_auc:.4f}, CV Std AUC: {std_auc:.4f}")
    cv_results.append({
        "Model": name,
        "CV Mean AUC": mean_auc,
        "CV Std AUC": std_auc
    })

# ==========================================================
# 6. Hyperparameter Tuning with GridSearchCV
# ==========================================================

print("\nTASK 6: GridSearchCV Hyperparameter Tuning")
param_grid = {
    'randomforestclassifier__n_estimators': [50, 100, 200],
    'randomforestclassifier__max_depth': [5, 10, None],
    'randomforestclassifier__min_samples_leaf': [1, 5]
}

# Make unscaled pipeline
pipeline = make_pipeline(
    SimpleImputer(strategy='median'),
    StandardScaler(),
    RandomForestClassifier(random_state=42)
)

print("Running Grid Search on Random Forest Pipeline...")
grid_search = GridSearchCV(
    pipeline,
    param_grid,
    cv=cv,
    scoring='roc_auc',
    n_jobs=-1
)
grid_search.fit(X_train, y_train)

best_pipeline = grid_search.best_estimator_
print(f"Best Parameters: {grid_search.best_params_}")
print(f"Best CV AUC: {grid_search.best_score_:.4f}")

# ==========================================================
# 7. Manual Learning Curve
# ==========================================================

print("\nTASK 7: Manual Learning Curve")
fractions = [0.2, 0.4, 0.6, 0.8, 1.0]
print(f"{'Training Fraction':<20} | {'Training AUC':<15} | {'Test AUC':<15}")

for f in fractions:
    subset_size = int(f * len(X_train))
    X_train_sub = X_train.iloc[:subset_size]
    y_train_sub = y_train.iloc[:subset_size]
    
    # Fit pipeline
    best_pipeline.fit(X_train_sub, y_train_sub)
    
    # Evaluate
    train_auc_sub = roc_auc_score(y_train_sub, best_pipeline.predict_proba(X_train_sub)[:, 1])
    test_auc_sub = roc_auc_score(y_test, best_pipeline.predict_proba(X_test)[:, 1])
    print(f"{f:<20} | {train_auc_sub:<15.4f} | {test_auc_sub:<15.4f}")

# Re-fit on full train set for saving
best_pipeline.fit(X_train, y_train)

# ==========================================================
# 8. Serialize and Reload Best Model
# ==========================================================

print("\nTASK 8: Serialize and Reload Best Model")
joblib.dump(best_pipeline, 'best_model.pkl')
joblib.dump(list(X.columns), 'feature_columns.pkl')
print("Model saved to best_model.pkl")

# Reload and predict on 2 handcrafted test rows
reloaded_model = joblib.load('best_model.pkl')

# Construct 2 samples from X_test to predict
sample_rows = X_test.head(2)
reloaded_predictions = reloaded_model.predict(sample_rows)
print(f"Test predictions on 2 handcrafted rows using reloaded model: {reloaded_predictions}")

# ==========================================================
# 9. Final Comparison Table
# ==========================================================

print("\nTASK 9: Final Comparison Table")
final_table_data = []

# Evaluate Logistic Regression test AUC
lr_model_cv.fit(X_train_scaled, y_train)
lr_test_auc = roc_auc_score(y_test, lr_model_cv.predict_proba(X_test_scaled)[:, 1])

# Evaluate Controlled Decision Tree test AUC
dt_ctrl_cv.fit(X_train_scaled, y_train)
dt_ctrl_test_auc = roc_auc_score(y_test, dt_ctrl_cv.predict_proba(X_test_scaled)[:, 1])

# Evaluate Random Forest test AUC
rf_cv.fit(X_train_scaled, y_train)
rf_test_auc = roc_auc_score(y_test, rf_cv.predict_proba(X_test_scaled)[:, 1])

# Evaluate Gradient Boosting test AUC
gb_cv.fit(X_train_scaled, y_train)
gb_test_auc = roc_auc_score(y_test, gb_cv.predict_proba(X_test_scaled)[:, 1])

test_auc_scores = {
    "Logistic Regression": lr_test_auc,
    "Controlled Decision Tree": dt_ctrl_test_auc,
    "Random Forest": rf_test_auc,
    "Gradient Boosting": gb_test_auc
}

for row in cv_results:
    name = row["Model"]
    final_table_data.append({
        "Model": name,
        "5-Fold CV Mean AUC": round(row["CV Mean AUC"], 4),
        "5-Fold CV Std AUC": round(row["CV Std AUC"], 4),
        "Test-Set AUC": round(test_auc_scores[name], 4)
    })

final_df = pd.DataFrame(final_table_data)
print(final_df.to_string(index=False))


print("\n========== Part 3 Completed ==========")