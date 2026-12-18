# Hybrid Clustering for Customer Segmentation

A Streamlit app that groups customers into segments using three clustering
methods and a majority vote between them, then scores and visualises each
result side by side.

## How it works

1. **Upload a CSV** of customers.
2. **Pick a mode**
   - *Standard Clustering*: choose any two or more numeric columns as features.
   - *RFM (E-commerce)*: the app builds Recency, Frequency and Monetary
     features from raw transactions. The CSV needs `CustomerID`,
     `InvoiceDate`, `InvoiceNo` and `Quantity`.
3. **Number of clusters** is chosen automatically: K-Means is tried for
   k = 2 to 6 and the k with the best silhouette score wins.
4. **Three base clusterers** run on the scaled features:
   - K-Means
   - Agglomerative (Ward linkage)
   - Deep clustering (an autoencoder in PyTorch, clustered in its latent space)
5. **Hybrid vote.** Each customer gets the label that at least two of the three
   methods agree on. If all three disagree, the K-Means label is used.
6. **Results** show a comparison table (Silhouette, Davies-Bouldin,
   Calinski-Harabasz), PCA scatter plots for all four labelings, the mean of
   each feature per segment, and a CSV download of the labelled customers.

## Run it

Requires Python 3.10 or newer.

```bash
python -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python -m streamlit run app.py
```

Then upload one of the sample files below (or your own).

## Sample data

| File | Use with |
|---|---|
| `data/sample_customers.csv` | Standard Clustering |
| `data/online_retail_sample.csv` | RFM (E-commerce) |

## Project layout

```
app.py                  Streamlit interface
src/preprocessing.py    scaling and RFM feature construction
src/clustering.py       K-Means, Agglomerative, hybrid majority vote
src/deep_clustering.py  autoencoder + clustering in latent space
src/evaluation.py       Silhouette, Davies-Bouldin, Calinski-Harabasz
src/utils.py            automatic choice of k
```

## Limitations

- The sample files are tiny and exist only to demonstrate the app.
- The number of clusters is capped at 6 for the automatic search.
- Clustering is unsupervised, so there is no ground truth. The scores above
  describe cluster separation, not whether the segments are useful to a
  business.
