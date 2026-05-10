# CHAPTER 12 — MACHINE LEARNING

A comprehensive collection of Python machine learning examples covering scikit-learn pipelines, gradient boosting, model interpretability, and PyTorch deep learning.

## 📁 Project Structure

```
CHAPTER 12 — MACHINE LEARNING/
├── sklearn_complete.py        # scikit-learn pipelines and model evaluation
├── xgb_lgb_shap.py           # XGBoost, LightGBM, SHAP, and Optuna
├── pytorch_loop.py           # PyTorch training loops and neural networks
└── README.md                 # This file
```

## 🚀 Features

### Traditional ML
- **scikit-learn**: Complete pipelines with preprocessing and feature selection
- **Model Evaluation**: Cross-validation, hyperparameter tuning, metrics
- **Data Preprocessing**: Column transformers, imputation, scaling, encoding

### Gradient Boosting
- **XGBoost**: High-performance gradient boosting with GPU support
- **LightGBM**: Fast training with native categorical support
- **SHAP**: Model interpretability and feature importance explanations

### Deep Learning
- **PyTorch**: Neural networks, custom datasets, training loops
- **Autograd**: Automatic differentiation and gradient computation
- **Model Management**: Saving, loading, and evaluation

### Advanced Topics
- **Optuna**: Bayesian hyperparameter optimization
- **Ensemble Methods**: Voting and stacking classifiers
- **Production Patterns**: Proper model evaluation and deployment

## 📋 Usage Examples

### scikit-learn Pipelines (`sklearn_complete.py`)
```python
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score

# Full ColumnTransformer + Pipeline
numeric_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler",  StandardScaler()),
])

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

# Proper train/eval split with stratification
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
full_pipeline.fit(X_tr, y_tr)
y_pred  = full_pipeline.predict(X_te)
y_proba = full_pipeline.predict_proba(X_te)[:,1]

print(classification_report(y_te, y_pred))
print(f"ROC-AUC: {roc_auc_score(y_te, y_proba):.4f}")

# Cross-validation
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scores = cross_val_score(full_pipeline, X, y, cv=cv, scoring="roc_auc", n_jobs=-1)
print(f"ROC-AUC: {scores.mean():.4f} ± {scores.std():.4f}")

# GridSearchCV — access nested params with __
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

# Inspecting transformations
full_pipeline["prep"].transformers_[0][1]["scaler"].mean_   # fitted scaler params
full_pipeline["prep"].get_feature_names_out()               # all output col names
```

### Gradient Boosting & Interpretability (`xgb_lgb_shap.py`)
```python
import xgboost as xgb, lightgbm as lgb, shap, optuna

# XGBoost
model = xgb.XGBClassifier(
    n_estimators=500, learning_rate=0.05,
    max_depth=6, min_child_weight=1,
    subsample=0.8, colsample_bytree=0.8,
    gamma=0,                     # min gain to make a split
    reg_alpha=0, reg_lambda=1,   # L1/L2 regularisation
    scale_pos_weight=neg/pos,    # class imbalance weight
    eval_metric=["logloss","auc"],
    early_stopping_rounds=50,
    device="cuda",               # GPU
    n_jobs=-1,
)
model.fit(X_tr, y_tr, eval_set=[(X_val,y_val)], verbose=100)
model.best_ntree_limit           # optimal from early stopping

# LightGBM — faster for large data
lgb_model = lgb.LGBMClassifier(
    n_estimators=1000, learning_rate=0.05,
    num_leaves=31,               # main complexity control (not max_depth!)
    min_data_in_leaf=20,
    feature_fraction=0.9,        # colsample per tree
    bagging_fraction=0.8, bagging_freq=5,
    lambda_l1=0, lambda_l2=0,
    cat_features=["city","role"], # native categoricals — no encoding needed!
    verbose=-1,
)
lgb_model.fit(X_tr, y_tr,
    eval_set=[(X_val,y_val)],
    callbacks=[lgb.early_stopping(50), lgb.log_evaluation(100)])

# SHAP — explain any model
explainer   = shap.TreeExplainer(lgb_model)
shap_values = explainer(X_test)         # Explanation object
shap.summary_plot(shap_values, X_test)  # global feature importance
shap.waterfall_plot(shap_values[0])     # single prediction explanation
shap.dependence_plot("age", shap_values.values, X_test)

# For non-tree models
explainer = shap.Explainer(sklearn_model, X_train_sample)
shap_values = explainer(X_test)

# Optuna Bayesian search
def objective(trial):
    params = {
        "n_estimators": trial.suggest_int("n", 100, 1000),
        "max_depth": trial.suggest_int("depth", 3, 9),
        "learning_rate": trial.suggest_float("lr", 1e-4, 0.3, log=True),
        "num_leaves": trial.suggest_int("leaves", 15, 127),
        "subsample": trial.suggest_float("sub", 0.5, 1.0),
    }
    model = lgb.LGBMClassifier(**params, n_jobs=-1, verbose=-1)
    return cross_val_score(model, X, y, cv=5, scoring="roc_auc").mean()

study = optuna.create_study(direction="maximize",
    sampler=optuna.samplers.TPESampler(seed=42))
study.optimize(objective, n_trials=100, n_jobs=4,
    callbacks=[optuna.study.MaxTrialsCallback(100)])
study.best_params; study.best_value
```

### PyTorch Deep Learning (`pytorch_loop.py`)
```python
import torch, torch.nn as nn, torch.optim as optim
from torch.utils.data import Dataset, DataLoader

# Tensors
t = torch.tensor([1.,2.,3.])
torch.zeros(3,4); torch.randn(3,4); torch.arange(10).float()
t.to("cuda"); t.cpu(); t.numpy()         # numpy shares memory (CPU only)
t.view(2,6); t.unsqueeze(0); t.squeeze()
t.permute(2,0,1)                         # reorder axes (HWC→CHW for images)

# Autograd
x = torch.tensor([2.0], requires_grad=True)
y = x**3 + 2*x - 1; y.backward()
x.grad   # 3*4 + 2 = 14
with torch.no_grad():   # inference — no gradient tracking
    preds = model(data)
loss.detach().item()    # Python float from tensor

# Custom Dataset
class MyDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.FloatTensor(X); self.y = torch.LongTensor(y)
    def __len__(self): return len(self.y)
    def __getitem__(self, i): return self.X[i], self.y[i]

loader = DataLoader(MyDataset(X_tr, y_tr),
    batch_size=64, shuffle=True, num_workers=4, pin_memory=True)

# Model
class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(20,128), nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(128,64), nn.ReLU(),
            nn.Linear(64,3),
        )
    def forward(self, x): return self.net(x)

model = Net().to("cuda" if torch.cuda.is_available() else "cpu")

# Training loop
opt  = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
sched= optim.lr_scheduler.CosineAnnealingLR(opt, T_max=50)
crit = nn.CrossEntropyLoss()

for epoch in range(100):
    model.train()
    for X_b, y_b in loader:
        X_b, y_b = X_b.to(device), y_b.to(device)
        opt.zero_grad()
        loss = crit(model(X_b), y_b)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)  # prevent exploding grad
        opt.step()
    sched.step()

    model.eval()
    with torch.no_grad():
        val_loss = sum(crit(model(xb.to(device)), yb.to(device)).item()
                       for xb, yb in val_loader)

# Save / Load
torch.save(model.state_dict(), "model.pt")
model.load_state_dict(torch.load("model.pt", map_location="cpu"))
model.eval()   # MUST — disables Dropout/BatchNorm training mode
```

## 🛠️ Requirements

### Core ML Libraries
- **scikit-learn**: `pip install scikit-learn`
- **XGBoost**: `pip install xgboost`
- **LightGBM**: `pip install lightgbm`
- **SHAP**: `pip install shap`
- **Optuna**: `pip install optuna`

### Deep Learning
- **PyTorch**: `pip install torch torchvision`
- **CUDA support**: Install appropriate PyTorch version for your GPU

### Development
- **jupyter**: `pip install jupyterlab`
- **matplotlib**: `pip install matplotlib`
- **seaborn**: `pip install seaborn`
- **pandas**: `pip install pandas`
- **numpy**: `pip install numpy`

## 📚 Learning Objectives

This codebase demonstrates:

1. **ML Pipelines**: End-to-end preprocessing, feature engineering, and modeling
2. **Model Evaluation**: Proper validation, cross-validation, and metrics
3. **Hyperparameter Tuning**: Grid search, random search, and Bayesian optimization
4. **Gradient Boosting**: XGBoost and LightGBM with advanced features
5. **Model Interpretability**: SHAP values for explainable AI
6. **Deep Learning**: PyTorch neural networks and training loops
7. **Production Patterns**: Model persistence, evaluation, and deployment

## 🔧 Getting Started

1. Install core dependencies:
   ```bash
   pip install scikit-learn xgboost lightgbm shap optuna
   pip install torch torchvision
   pip install jupyterlab matplotlib seaborn pandas numpy
   ```

2. Run individual examples:
   ```bash
   python sklearn_complete.py
   python xgb_lgb_shap.py
   python pytorch_loop.py
   ```

3. Start Jupyter for interactive experimentation:
   ```bash
   jupyter lab
   ```

## 📖 Best Practices Covered

- **Pipeline Architecture**: Reproducible preprocessing and modeling
- **Proper Validation**: Stratified splits and cross-validation
- **Feature Engineering**: Missing value handling, encoding, scaling
- **Hyperparameter Optimization**: Systematic parameter search
- **Model Interpretability**: SHAP explanations for transparency
- **Deep Learning**: Proper training loops and model management
- **Performance**: GPU acceleration and parallel processing

## 🚀 Advanced Topics

- **Ensemble Methods**: Voting and stacking classifiers
- **Gradient Boosting**: Advanced parameters and GPU training
- **Bayesian Optimization**: Optuna for efficient hyperparameter search
- **Explainable AI**: SHAP for model interpretability
- **Neural Networks**: Custom architectures and training strategies
- **Production ML**: Model serialization and deployment patterns

## 🤝 Contributing

This is an educational repository. Feel free to:
- Add more ML algorithms and examples
- Improve model evaluation and validation techniques
- Add more deep learning architectures
- Update documentation with additional use cases
- Share optimization and deployment strategies

---

*Part of a larger educational series on Python machine learning and AI.*

