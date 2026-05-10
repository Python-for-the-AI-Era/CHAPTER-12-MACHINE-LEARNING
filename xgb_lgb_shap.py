import xgboost as xgb, lightgbm as lgb, shap, optuna

# ── XGBoost ───────────────────────────────────────────────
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

# ── LightGBM — faster for large data ─────────────────────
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

# ── SHAP — explain any model ──────────────────────────────
explainer   = shap.TreeExplainer(lgb_model)
shap_values = explainer(X_test)         # Explanation object
shap.summary_plot(shap_values, X_test)  # global feature importance
shap.waterfall_plot(shap_values[0])     # single prediction explanation
shap.dependence_plot("age", shap_values.values, X_test)

# For non-tree models
explainer = shap.Explainer(sklearn_model, X_train_sample)
shap_values = explainer(X_test)

# ── Optuna Bayesian search ────────────────────────────────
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