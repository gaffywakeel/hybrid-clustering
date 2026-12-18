
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

def find_optimal_k(X, max_k=6):
    best_k, best_score = 2, -1
    for k in range(2, max_k+1):
        labels = KMeans(n_clusters=k, random_state=42).fit_predict(X)
        score = silhouette_score(X, labels)
        if score > best_score:
            best_k, best_score = k, score
    return best_k
