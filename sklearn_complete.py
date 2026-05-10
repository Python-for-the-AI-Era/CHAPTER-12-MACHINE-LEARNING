from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, MinMaxScaler, RobustScaler, PowerTransformer
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.feature_selection import SelectKBest, f_classif, mutual_info_classif, RFE
from sklearn.model_selection import (
    train_test_split, StratifiedKFold, cross_val_score,
    cross_validate, GridSearchCV, RandomizedSearchCV
)
from sklearn.linear_model import LogisticRegression, Ridge, Lasso, ElasticNet, SGDClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier, StackingClassifier
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score,
    f1_score, precision_recall_curve, mean_squared_error, r2_score
)

# ── Full ColumnTransformer + Pipeline ─────────────────────
numeric_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler",  StandardScaler()),
])
# RobustScaler for data with outliers; PowerTransformer for skewed

categorical_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False, drop="if_binary")),
])

preprocessor = ColumnTransformer([
    ("num", numeric_pipe, ["age","income","score"]),
    ("cat", categorical_pipe, ["city","role"]),
], remainder="drop")

full_pipeline = Pipeline([
    ("prep",    preprocessor),
    ("sel",     SelectKBest(mutual_info_classif, k=10)),
    ("model",   LogisticRegression(max_iter=1000, C=1.0)),
])

# ── Proper train/eval split with stratification ───────────
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
full_pipeline.fit(X_tr, y_tr)
y_pred  = full_pipeline.predict(X_te)
y_proba = full_pipeline.predict_proba(X_te)[:,1]

print(classification_report(y_te, y_pred))
print(f"ROC-AUC: {roc_auc_score(y_te, y_proba):.4f}")

# ── Cross-validation ──────────────────────────────────────
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scores = cross_val_score(full_pipeline, X, y, cv=cv, scoring="roc_auc", n_jobs=-1)
print(f"ROC-AUC: {scores.mean():.4f} ± {scores.std():.4f}")

cross_validate(full_pipeline, X, y, cv=cv,
    scoring=["accuracy","f1","roc_auc"],
    return_train_score=True,   # detect overfitting if train >> val
    n_jobs=-1)

# ── GridSearchCV — access nested params with __ ───────────
param_grid = {
    "model__C": [0.01, 0.1, 1, 10, 100],
    "model__penalty": ["l1","l2"],
    "sel__k": [5, 10, 15, "all"],
}
search = GridSearchCV(full_pipeline, param_grid, cv=5,
                       scoring="roc_auc", n_jobs=-1, refit=True)
search.fit(X_tr, y_tr)
search.best_params_; search.best_score_
best_model = search.best_estimator_   # refitted on full train set

# ── RandomizedSearchCV ────────────────────────────────────
from scipy.stats import uniform, randint
RandomizedSearchCV(full_pipeline,
    {"model__C": uniform(0.001, 100)},
    n_iter=100, cv=5, n_jobs=-1)

# ── Inspecting transformations ────────────────────────────
full_pipeline["prep"].transformers_[0][1]["scaler"].mean_   # fitted scaler params
full_pipeline["prep"].get_feature_names_out()               # all output col names