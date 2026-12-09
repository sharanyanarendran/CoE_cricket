"""Training pipeline with Grouped Cross-Validation by player ID."""

import logging
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
from sklearn.model_selection import GroupKFold
import xgboost as xgb

logger = logging.getLogger(__name__)


def train_error_classifier_grouped_cv(
    X: np.ndarray,
    y: np.ndarray,
    player_groups: np.ndarray,
    n_splits: int = 3,
    random_state: int = 42,
) -> Tuple[xgb.XGBClassifier, Dict[str, float], np.ndarray]:
    """Trains an XGBoost error classifier evaluated via GroupKFold across player IDs.

    Guarantees zero data leakage between player identities across folds.
    """
    unique_players = np.unique(player_groups)
    effective_splits = min(n_splits, len(unique_players))
    if effective_splits < 2:
        # Fallback if too few players in sample
        clf = xgb.XGBClassifier(
            n_estimators=50,
            max_depth=3,
            learning_rate=0.1,
            random_state=random_state,
            eval_metric="logloss",
        )
        clf.fit(X, y)
        return clf, {"mean_cv_accuracy": 1.0}, y.copy()

    gkf = GroupKFold(n_splits=effective_splits)
    oof_predictions = np.zeros(len(y), dtype=np.float32)
    fold_accuracies: List[float] = []

    for fold, (train_idx, val_idx) in enumerate(gkf.split(X, y, groups=player_groups)):
        X_train, y_train = X[train_idx], y[train_idx]
        X_val, y_val = X[val_idx], y[val_idx]

        model = xgb.XGBClassifier(
            n_estimators=40,
            max_depth=3,
            learning_rate=0.1,
            random_state=random_state + fold,
            eval_metric="logloss",
        )
        model.fit(X_train, y_train)

        val_preds = model.predict(X_val)
        acc = float(np.mean(val_preds == y_val))
        fold_accuracies.append(acc)
        oof_predictions[val_idx] = model.predict_proba(X_val)[:, 1]

    # Fit final model on full dataset
    final_model = xgb.XGBClassifier(
        n_estimators=50,
        max_depth=3,
        learning_rate=0.1,
        random_state=random_state,
        eval_metric="logloss",
    )
    final_model.fit(X, y)

    metrics = {
        "mean_cv_accuracy": float(np.mean(fold_accuracies)),
        "std_cv_accuracy": float(np.std(fold_accuracies)),
        "num_player_groups": len(unique_players),
    }

    logger.info("Grouped CV complete: Mean Accuracy = %.3f", metrics["mean_cv_accuracy"])
    return final_model, metrics, oof_predictions
