import numpy as np
import pandas as pd
import streamlit as st

from model import FEATURES, gain, predict, reasons, train

st.set_page_config(page_title="COD Return Risk", page_icon="📦", layout="wide")


@st.cache_resource(show_spinner="Training the model…")
def load():
    return train()


def check(df):
    """Return (clean data, error message)."""
    missing = [c for c in FEATURES if c not in df.columns]
    if missing:
        return None, "Add these columns: " + ", ".join(missing)
    if df.empty:
        return None, "The file has no orders."
    df = df.copy()
    cols = list(FEATURES)
    df[cols] = df[cols].apply(pd.to_numeric, errors="coerce")
    values = df[cols]
    bad = ~np.isfinite(values).all(axis=1) | (values < 0).any(axis=1)
    bad |= df.past_returns > df.past_orders
    bad |= df.pincode_return_rate > 1
    if bad.any():
        rows = ", ".join(str(i + 2) for i in np.flatnonzero(bad)[:5])
        return None, (f"Fix CSV row(s) {rows}: use non-negative numbers, a pincode "
                      "rate from 0 to 1, and past returns no higher than past orders.")
    return df, None


bundle = load()

st.title("Which COD orders will come back?")
st.write("Score orders before shipping. This demo is trained on synthetic data.")

with st.sidebar:
    st.header("Your costs")
    margin = st.number_input("Profit per delivered order (₹)", 1, 100000, 250)
    loss = st.number_input("Loss per returned order (₹)", 1, 100000, 180)
    conversion = st.slider(
        "Genuine buyers who will prepay if asked (%)", 0, 100, 60) / 100

val, test = bundle["val"], bundle["test"]
val_risk, test_risk = predict(bundle, val), predict(bundle, test)
grid = np.round(np.arange(0.05, 1.01, 0.01), 2)
val_gains = [gain(val.returned, val_risk, c, margin, loss, conversion) for c in grid]
best = float(grid[int(np.argmax(val_gains))])

cutoff = st.sidebar.slider(
    "Ask for prepayment at risk of", 0.05, 1.0, best, 0.01,
    key=f"cut-{margin}-{loss}-{conversion}",
    help="Starts at the most profitable value on validation data.")

orders_tab, profit_tab, model_tab = st.tabs(["Score orders", "Profit", "Model"])

with orders_tab:
    sample = test[list(FEATURES)].head(25).copy()
    sample.insert(0, "order_id", [f"ORD{i:04d}" for i in range(1, 26)])
    st.download_button("Download sample CSV", sample.to_csv(index=False),
                       "sample_orders.csv", "text/csv")
    file = st.file_uploader("Upload orders (CSV)", type="csv")
    try:
        raw = pd.read_csv(file) if file else sample
        data, error = check(raw)
    except (ValueError, UnicodeDecodeError):
        data, error = None, "This file could not be read. Save it as a UTF-8 CSV."

    if error:
        st.error(error)
    else:
        if not file:
            st.info("Showing sample orders. Upload a CSV to score your own.")
        data["risk"] = predict(bundle, data)
        data["action"] = np.select(
            [data.risk >= cutoff, data.risk >= cutoff * 0.6],
            ["Ask for prepayment", "Confirm by phone"], "Ship")
        data["main_reasons"] = reasons(bundle, data)
        data = data.sort_values("risk", ascending=False)

        counts = data.action.value_counts()
        for col, name in zip(st.columns(3),
                             ["Ship", "Confirm by phone", "Ask for prepayment"]):
            col.metric(name, int(counts.get(name, 0)))

        front = [c for c in ["order_id"] if c in data] + ["risk", "action", "main_reasons"]
        st.dataframe(
            data[front + list(FEATURES)], hide_index=True,
            column_config={"risk": st.column_config.ProgressColumn(
                "risk", min_value=0, max_value=1, format="%.2f")})
        st.download_button("Download results", data.to_csv(index=False),
                           "scored_orders.csv", "text/csv")

with profit_tab:
    extra = gain(test.returned, test_risk, cutoff, margin, loss, conversion)
    st.metric(f"Estimated gain on {len(test):,} unseen test orders", f"₹{extra:,.0f}")
    st.caption("Compared with shipping every order. A simulation, not real savings. "
               "Phone confirmation is not included in this estimate.")
    curve = pd.DataFrame({"Cut-off": grid, "Gain (₹)": [
        gain(test.returned, test_risk, c, margin, loss, conversion) for c in grid]})
    st.line_chart(curve, x="Cut-off", y="Gain (₹)")

with model_tab:
    st.write(f"Selected model: **{bundle['name']}** (higher PR-AUC on validation data).")
    st.dataframe(bundle["scores"].round(3))
    st.write(f"Return rate in test data: {test.returned.mean():.1%}")
