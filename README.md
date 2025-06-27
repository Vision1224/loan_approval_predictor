# Loan Approval Predictor

This project demonstrates a simple machine learning model served via a Flask API.

## Setup

1. Train model in `loan_model.ipynb`
2. Run `app.py` to start the API
3. Send POST requests to `/predict` with JSON input

## Run with Docker

```
docker build -t loan-predictor .
docker run -p 5000:5000 loan-predictor
```
