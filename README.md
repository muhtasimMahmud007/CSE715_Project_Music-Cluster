# CSE715_Project_Music-Cluster
Music clustering project with three difficulty levels (Easy/Medium/Hard): learn embeddings with VAE, ConvVAE and β-VAE from MFCC/log-mel features, then cluster using K-Means, Agglomerative and DBSCAN. Includes evaluation metrics and visualization scripts.

# Hybrid Music Clustering (VAE / ConvVAE / β-VAE)

Unsupervised music clustering using VAE-family representation learning and classical clustering in latent space.  
Three tasks are included: **Easy** (MFCC + VAE), **Medium** (log-mel + ConvVAE), and **Hard** (log-mel + β-VAE).

## Project structure
- `notebooks/` — experiments and visualization
- `src/` — feature extraction, models, clustering, metrics
- `figures/` — t-SNE/UMAP plots and reconstructions (optional)
- `report/` — LaTeX report

## Methods
### Representation learning
- VAE (MLP) on MFCC vectors (Easy)
- ConvVAE on log-mel spectrograms (Medium)
- β-VAE (stronger KL regularization) on log-mel spectrograms (Hard)

### Clustering
- K-Means
- Agglomerative clustering
- DBSCAN (with noise fraction reporting)

### Evaluation
- Internal metrics: Silhouette, Calinski–Harabasz, Davies–Bouldin
- Label-based metrics (if labels exist): ARI, NMI, Purity

## Setup
```bash
git clone <your-repo-url>
cd <your-repo>
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

