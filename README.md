# COD Return Risk Predictor

**Live demo:** [Open the app](https://cod-return-risk-predictor-gmyk8jbompjskifpkplhyx.streamlit.app/)

Scores cash-on-delivery (COD) orders before shipping and suggests an action: **ship**, **confirm by phone**, or **ask for prepayment**.

Built with Python, pandas, NumPy, scikit-learn and Streamlit.

## Features

- Upload orders as a CSV and get a risk score for each one
- See the main reasons behind each score
- Simulate profit at different risk cut-offs
- Compare logistic regression with random forest
- Download the scored results

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Project structure

```
├── app.py             # Streamlit interface
├── model.py           # Data, training and profit logic
├── requirements.txt   # Dependencies
└── README.md
```

## Input columns

| Column | Meaning |
|---|---|
| `order_value` | Order amount in ₹ |
| `pincode_return_rate` | Return rate of the pincode (0 to 1) |
| `past_orders` | Customer's previous orders |
| `past_returns` | Customer's previous returns |
| `delivery_days` | Expected delivery time in days |
| `discount_pct` | Discount percentage |
| `address_length` | Number of characters in the address |
| `is_night_order` | 1 if ordered at night, else 0 |

An `order_id` column is optional.

## How it works

- 8,000 synthetic orders are split 60/20/20 into train, validation and test sets.
- The model with the higher PR-AUC on validation data is selected.
- The cut-off is chosen for profit on validation data and reported on test data.
- Reasons show how much the risk drops when a value is replaced by a typical one.

## Limitations

- The data is synthetic, so scores and savings say nothing about a real business.
- Prepayment behaviour is an assumption.
- The phone-confirmation band (from 60% of the cut-off) is a simple rule, not optimised.
- A real system must check that pincode-based decisions don't treat areas unfairly.
- Do not upload real customer data to a public demo.
