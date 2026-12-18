
import streamlit as st
import pandas as pd
from src.preprocessing import preprocess_data, create_rfm
from src.clustering import run_kmeans, run_agglomerative, hybrid_advanced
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
        rfm = create_rfm(df)
        st.write(rfm.head())
        features = ['Recency','Frequency','Monetary']
        X_scaled, _ = preprocess_data(rfm, features)
        working_df = rfm

    else:
        features = st.multiselect("Select Features", df.columns)
        if len(features) < 2:
            st.warning("Select at least 2 features")
            st.stop()
        X_scaled, _ = preprocess_data(df, features)
        working_df = df

    k = find_optimal_k(X_scaled)
    st.success(f"Optimal K: {k}")

    if st.button("Run Clustering"):
        k_labels = run_kmeans(X_scaled, k)
        a_labels = run_agglomerative(X_scaled, k)
        d_labels, _ = deep_cluster(X_scaled, k)

        labels = hybrid_advanced(k_labels, a_labels, d_labels)

        metrics = evaluate(X_scaled, labels)
        st.write(metrics)

        pca = PCA(n_components=2)
        X_pca = pca.fit_transform(X_scaled)

        fig, ax = plt.subplots()
        sns.scatterplot(x=X_pca[:,0], y=X_pca[:,1], hue=labels, ax=ax)
        st.pyplot(fig)

        working_df['Cluster'] = labels
        st.write(working_df.groupby('Cluster').mean(numeric_only=True))

        csv = working_df.to_csv(index=False).encode('utf-8')
        st.download_button("Download Results", csv, "results.csv")
