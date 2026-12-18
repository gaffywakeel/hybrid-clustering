
import pandas as pd
from sklearn.preprocessing import StandardScaler

def preprocess_data(df, features):
    X = df[features].copy()
    X = X.fillna(X.mean(numeric_only=True))
    scaler = StandardScaler()
    return scaler.fit_transform(X), scaler

def create_rfm(df):
    df = df.copy()
    df['InvoiceDate'] = pd.to_datetime(df['InvoiceDate'])
    snapshot_date = df['InvoiceDate'].max()

    rfm = df.groupby('CustomerID').agg({
        'InvoiceDate': lambda x: (snapshot_date - x.max()).days,
        'InvoiceNo': 'nunique',
        'Quantity': 'sum'
    }).reset_index()

    rfm.columns = ['CustomerID','Recency','Frequency','Monetary']
    return rfm
