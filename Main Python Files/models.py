"""Model specifications, selection, and prediction."""

import numpy as np
import pandas as pd

SEED = 42


def model_specs():
    from lightgbm import LGBMRegressor
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LinearRegression, Ridge
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from xgboost import XGBRegressor

    def pipeline(estimator, scale=False):
        steps = [("imputer", SimpleImputer(strategy="median", keep_empty_features=True))]
        if scale:
            steps.append(("scaler", StandardScaler()))
        return Pipeline(steps + [("model", estimator)])

    return {
        "Linear": (pipeline(LinearRegression(), scale=True), {}),
        "Ridge": (pipeline(Ridge(), scale=True), {"model__alpha": [0.01, 0.1, 1, 10, 100]}),
        "LightGBM": (
            pipeline(LGBMRegressor(random_state=SEED, n_jobs=1, verbosity=-1)),
            {
                "model__n_estimators": [100, 200, 400, 600],
                "model__learning_rate": [0.02, 0.05, 0.10],
                "model__max_depth": [3, 5, 7],
                "model__num_leaves": [7, 15],
                "model__min_child_samples": [20, 50, 80],
            },
        ),
        "XGBoost": (
            pipeline(XGBRegressor(
                random_state=SEED, n_jobs=1, verbosity=0, objective="reg:squarederror"
            )),
            {
                "model__n_estimators": [100, 200, 400, 600],
                "model__learning_rate": [0.02, 0.05, 0.10],
                "model__max_depth": [2, 3, 5],
                "model__min_child_weight": [5, 15, 30],
            },
        ),
    }


def select_models(development, columns, n_splits=5):
    from sklearn.metrics import mean_absolute_error
    from sklearn.model_selection import GroupKFold, RandomizedSearchCV, cross_val_score

    X = development[columns]
    y = development["actual"]
    folds = list(GroupKFold(n_splits=n_splits).split(X, y, development["household_id"]))
    baseline = development["persistence"]
    baseline_mae = np.mean([
        mean_absolute_error(y.iloc[valid], baseline.iloc[valid]) for _, valid in folds
    ])
    rows = [{"model": "Persistence", "cv_mae": baseline_mae, "parameters": {}}]
    fitted = {}
    scoring = "neg_mean_absolute_error"

    for name, (estimator, options) in model_specs().items():
        if options:
            candidate_count = int(np.prod([len(values) for values in options.values()]))
            search = RandomizedSearchCV(
                estimator, options, n_iter=min(candidate_count, 10),
                cv=folds, scoring=scoring, refit=True, random_state=SEED,
                n_jobs=-1, error_score="raise",
            ).fit(X, y)
            fitted[name] = search.best_estimator_
            mae = -search.best_score_
            parameters = search.best_params_
        else:
            mae = -cross_val_score(estimator, X, y, scoring=scoring, cv=folds).mean()
            fitted[name] = estimator.fit(X, y)
            parameters = {}
        rows.append({"model": name, "cv_mae": float(mae), "parameters": parameters})

    return fitted, pd.DataFrame(rows).sort_values("cv_mae")


def development_predictions(examples, estimator, columns, n_splits=5):
    from sklearn.base import clone
    from sklearn.model_selection import GroupKFold

    X = examples[columns]
    y = examples["actual"]
    groups = examples["household_id"]
    output = pd.Series(index=X.index, dtype=float)
    for train, valid in GroupKFold(n_splits=n_splits).split(X, y, groups):
        fit = clone(estimator).fit(X.iloc[train], y.iloc[train])
        output.iloc[valid] = fit.predict(X.iloc[valid])
    return output


def final_predictions(examples, fitted, columns):
    from features import METADATA

    result = examples[METADATA].copy()
    for name, estimator in fitted.items():
        result[name] = estimator.predict(examples[columns])
    return result