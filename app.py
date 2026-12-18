
import streamlit as st
import pandas as pd
from src.preprocessing import preprocess_data, create_rfm
from src.clustering import run_kmeans, run_agglomerative, hybrid_vote
from src.deep_clustering import deep_cluster
from src.evaluation import evaluate
from src.utils import find_optimal_k
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
import seaborn as sns

st.set_page_config(layout="wide")
st.title("Hybrid Clustering Framework (Advanced)")

mode = st.radio("Select Mode", ["Standard Clustering","RFM (E-commerce)"])

file = st.file_uploader("Upload CSV", type=["csv"])

if file:
    df = pd.read_csv(file)
    st.write(df.head())

    if mode == "RFM (E-commerce)":
        st.info("Using RFM Model")
        needed = ['CustomerID','InvoiceDate','InvoiceNo','Quantity']
        if any(c not in df.columns for c in needed):
            st.warning("RFM mode needs these columns: " + ", ".join(needed))
            st.stop()
        rfm_df = create_rfm(df)
        st.write(rfm_df.head())
        features = ['Recency','Frequency','Monetary']
        X_scaled, _ = preprocess_data(rfm_df, features)
        working_df = rfm_df

    else:
        # customer IDs and non-numeric fields carry no information for clustering
        options = [c for c in df.select_dtypes(include='number').columns if not c.lower().endswith('id')]
        features = st.multiselect("Select Features", options)
        if len(features) < 2:
            st.warning("Select at least 2 features")
            st.stop()
        X_scaled, _ = preprocess_data(df, features)
        working_df = df

    optimal_k = find_optimal_k(X_scaled)
    st.success(f"Optimal K: {optimal_k}")

    if st.button("Run Clustering"):
        kmeans_labels = run_kmeans(X_scaled, optimal_k)
        agglo_labels = run_agglomerative(X_scaled, optimal_k)
        deep_labels, _ = deep_cluster(X_scaled, optimal_k)
        hybrid_labels = hybrid_vote(kmeans_labels, agglo_labels, deep_labels)

        all_labels = {
            "K-Means": kmeans_labels,
            "Agglomerative": agglo_labels,
            "Deep Clustering": deep_labels,
            "Hybrid": hybrid_labels
        }

        st.subheader("Evaluation")
        scores = {name: evaluate(X_scaled, labels) for name, labels in all_labels.items()}
        st.dataframe(pd.DataFrame(scores).T)

        st.subheader("Cluster Visualisation (PCA)")
        pca = PCA(n_components=2)
        X_pca = pca.fit_transform(X_scaled)

        cols = st.columns(2)
        for i, (name, labels) in enumerate(all_labels.items()):
            fig, ax = plt.subplots()
            sns.scatterplot(x=X_pca[:,0], y=X_pca[:,1], hue=labels, palette='tab10', ax=ax)
            ax.set_title(name)
            cols[i % 2].pyplot(fig)

        st.subheader("Segment Profiles")
        working_df['Cluster'] = hybrid_labels
        profile = working_df.drop(columns='CustomerID', errors='ignore')
        st.write(profile.groupby('Cluster').mean(numeric_only=True))

        csv = working_df.to_csv(index=False).encode('utf-8')
        st.download_button("Download Results", csv, "results.csv")
