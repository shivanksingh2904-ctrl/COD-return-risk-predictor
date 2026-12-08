# COD Return Risk Predictor

Scores cash-on-delivery orders before shipping and suggests an action:
ship, confirm by phone, or ask for prepayment.

## Run locally

    pip install -r requirements.txt
    streamlit run app.py

## Deploy on Streamlit Community Cloud

1. Create a GitHub repository.
2. Upload `app.py`, `model.py`, `requirements.txt` and `README.md` to its root.
3. Sign in at https://share.streamlit.io with GitHub.
4. Click **Create app**, pick the repository and branch, set the main file to `app.py`.
5. Click **Deploy**.

## How it works

- 8,000 synthetic orders, split 60/20/20 into train, validation and test.
- Logistic regression and random forest are compared on validation PR-AUC.
- The cut-off is chosen for profit on validation data and reported on test data.
- Reasons show how much the risk drops when a value is replaced by a typical one.

## Limitations

- The data is synthetic, so scores and savings say nothing about a real business.
- The prepayment behaviour is an assumption.
- The phone-confirmation band (60% of the cut-off) is a simple rule, not optimised.
- A real system must check pincode-based decisions for unfair treatment of areas.
- Do not upload real customer data to a public demo.
