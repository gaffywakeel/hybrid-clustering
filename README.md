# Hybrid Clustering Framework (Final Year Project)

## Overview
Hybrid ensemble clustering (KMeans + Agglomerative + Deep Autoencoder) with RFM feature engineering and a Streamlit UI.

## Run
pip install -r requirements.txt
python -m streamlit run app.py

## Datasets
- data/sample_customers.csv (simple)
- data/online_retail_sample.csv (for RFM)

## Notes
- For RFM, dataset must include: CustomerID, InvoiceDate, InvoiceNo, Quantity
