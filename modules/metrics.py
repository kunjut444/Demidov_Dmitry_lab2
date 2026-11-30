import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def regression_report(y_true, y_pred):
    """R², MAE, RMSE (в рублях) и MAPE (в %)"""
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    return {
        "R2": r2_score(y_true, y_pred),
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "MAPE_%": float(np.mean(np.abs(y_true - y_pred) / y_true) * 100),
    }
