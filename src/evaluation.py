
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score

def evaluate(X, labels):
    return {
        "Silhouette": float(silhouette_score(X, labels)),
        "Davies-Bouldin": float(davies_bouldin_score(X, labels)),
        "Calinski-Harabasz": float(calinski_harabasz_score(X, labels))
    }
