"""Synthetic data, model training and the profit rule."""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FEATURES = {
    "order_value": "Order value",
    "pincode_return_rate": "Pincode return rate",
    "past_orders": "Order history",
    "past_returns": "Past returns",
    "delivery_days": "Delivery time",
    "discount_pct": "Discount",
    "address_length": "Address detail",
    "is_night_order": "Night order",
}


def make_data(n=8000, seed=42):
    """Fake COD orders. The return pattern below is an assumption, not real data."""
    rng = np.random.default_rng(seed)
    past_orders = rng.poisson(2, n)
    df = pd.DataFrame({
        "order_value": rng.lognormal(6.8, 0.6, n).round(),
        "pincode_return_rate": rng.beta(2, 8, n).round(3),
        "past_orders": past_orders,
        "past_returns": rng.binomial(past_orders, rng.beta(1.2, 5, n)),
        "delivery_days": rng.integers(1, 11, n),
        "discount_pct": rng.integers(0, 71, n),
        "address_length": rng.integers(10, 121, n),
        "is_night_order": rng.binomial(1, 0.2, n),
    })
    score = (
        -2.4
        + 0.0002 * df.order_value
        + 4.0 * df.pincode_return_rate
        - 0.2 * df.past_orders
        + 0.8 * df.past_returns
        + 0.15 * df.delivery_days
        + 0.012 * df.discount_pct
        - 0.012 * df.address_length
        + 0.4 * df.is_night_order
    )
    df["returned"] = rng.binomial(1, 1 / (1 + np.exp(-score)))
    return df


def train():
    """60% train, 20% validation (model and cut-off), 20% test (reporting)."""
    df = make_data()
    train_df, rest = train_test_split(
        df, test_size=0.4, stratify=df.returned, random_state=1)
    val, test = train_test_split(
        rest, test_size=0.5, stratify=rest.returned, random_state=1)
    cols = list(FEATURES)
    candidates = {
        "Logistic regression": make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=1000)),
        "Random forest": RandomForestClassifier(
            n_estimators=150, min_samples_leaf=20, random_state=1),
    }
    scores = {}
    for name, m in candidates.items():
        m.fit(train_df[cols], train_df.returned)
        p = m.predict_proba(val[cols])[:, 1]
        scores[name] = {
            "PR-AUC": average_precision_score(val.returned, p),
            "ROC-AUC": roc_auc_score(val.returned, p),
        }
    best = max(scores, key=lambda k: scores[k]["PR-AUC"])
    return {
        "model": candidates[best], "name": best,
        "scores": pd.DataFrame(scores).T,
        "val": val, "test": test,
        "baseline": train_df[cols].median(),
    }


def predict(bundle, df):
    return bundle["model"].predict_proba(df[list(FEATURES)])[:, 1]


def reasons(bundle, df, top=2):
    """What raises risk compared with a typical order."""
    X = df[list(FEATURES)].astype(float)
    base = predict(bundle, X)
    effect = {}
    for col, label in FEATURES.items():
        changed = X.copy()
        changed[col] = float(bundle["baseline"][col])
        effect[label] = base - predict(bundle, changed)
    effect = pd.DataFrame(effect, index=df.index)
    return effect.apply(
        lambda r: ", ".join(r[r > 0.02].nlargest(top).index)
        or "No major factor", axis=1)


def gain(returned, risk, cutoff, margin, loss, conversion):
    """Extra profit over shipping everything, if risky orders must prepay.

    Assumes would-be returners never prepay, and a share `conversion`
    of genuine buyers do.
    """
    held = risk >= cutoff
    saved = (held & (returned == 1)).sum() * loss
    missed = (held & (returned == 0)).sum() * margin * (1 - conversion)
    return float(saved - missed)
