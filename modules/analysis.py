import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression


def iqr_bounds(s, k=1.5):
    q1, q3 = s.quantile([0.25, 0.75])
    iqr = q3 - q1
    return q1 - k * iqr, q3 + k * iqr


def outlier_table(df, cols, k=1.5):
    rows = []
    for c in cols:
        s = df[c].dropna()
        lo, hi = iqr_bounds(s, k)
        rows.append({
            "feature": c, "n": len(s), "min": s.min(), "median": s.median(), "max": s.max(),
            "iqr_low": lo, "iqr_high": hi,
            "n_iqr": int(((s < lo) | (s > hi)).sum()),
        })
    return pd.DataFrame(rows).set_index("feature")


def vif_table(df):
    X = df.dropna()
    out = {}
    for c in X.columns:
        others = X.drop(columns=c)
        r2 = LinearRegression().fit(others, X[c]).score(others, X[c])
        out[c] = np.inf if r2 >= 1 else 1 / (1 - r2)
    return pd.Series(out, name="VIF").sort_values(ascending=False)
