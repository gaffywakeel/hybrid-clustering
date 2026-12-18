
import numpy as np
from sklearn.cluster import KMeans, AgglomerativeClustering

def run_kmeans(X, k):
    return KMeans(n_clusters=k, random_state=42).fit_predict(X)

def run_agglomerative(X, k):
    return AgglomerativeClustering(n_clusters=k).fit_predict(X)

def hybrid_advanced(k_labels, a_labels, d_labels):
    hybrid = []
    for i in range(len(k_labels)):
        votes = [k_labels[i], a_labels[i], d_labels[i]]
        hybrid.append(max(set(votes), key=votes.count))
    return np.array(hybrid)
