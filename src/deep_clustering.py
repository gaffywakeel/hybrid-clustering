
import torch
import torch.nn as nn
from sklearn.cluster import KMeans

class Autoencoder(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(dim,16), nn.ReLU(),
            nn.Linear(16,8), nn.ReLU(),
            nn.Linear(8,2)
        )
        self.decoder = nn.Sequential(
            nn.Linear(2,8), nn.ReLU(),
            nn.Linear(8,16), nn.ReLU(),
            nn.Linear(16,dim)
        )

    def forward(self,x):
        z = self.encoder(x)
        return self.decoder(z)

def deep_cluster(X, k):
    torch.manual_seed(42)
    X_t = torch.tensor(X, dtype=torch.float32)
    model = Autoencoder(X.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=0.001)
    loss_fn = nn.MSELoss()

    for _ in range(300):
        opt.zero_grad()
        loss = loss_fn(model(X_t), X_t)
        loss.backward()
        opt.step()

    with torch.no_grad():
        latent = model.encoder(X_t).numpy()

    labels = KMeans(n_clusters=k, random_state=42).fit_predict(latent)
    return labels, latent
