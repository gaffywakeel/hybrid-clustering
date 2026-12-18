
import numpy as np
from collections import Counter
from sklearn.cluster import KMeans, AgglomerativeClustering

def run_kmeans(X, k):
    return KMeans(n_clusters=k, random_state=42).fit_predict(X)

def run_agglomerative(X, k):
    return AgglomerativeClustering(n_clusters=k, linkage='ward').fit_predict(X)

def hybrid_vote(kmeans_labels, agglo_labels, deep_labels):
    """Hybrid label H_i is the mode of the three base labels."""
    hybrid = []
    for i in range(len(kmeans_labels)):
        votes = [kmeans_labels[i], agglo_labels[i], deep_labels[i]]
        label, count = Counter(votes).most_common(1)[0]
        if count == 1:
            # all three disagree, so no majority - fall back to K-Means
            hybrid.append(kmeans_labels[i])
        else:
            hybrid.append(label)
    return np.array(hybrid)
