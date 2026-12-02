import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn_extra.cluster import KMedoids
from sklearn.metrics import silhouette_score
import math

from .data_augmentation_contrastive_learning import PPGAugmentConfig, PPGContrastiveViewGenerator
from .SimCLR_loss import ntxent_loss, ContrastiveConfig

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class EarlyStopping:
    def __init__(self, patience=7, min_delta=0, path='checkpoint.pt'):
        self.patience = patience
        self.min_delta = min_delta
        self.path = path
        self.counter = 0
        self.best_loss = None
        self.early_stop = False

    def __call__(self, val_loss, model):
        if self.best_loss is None:
            self.best_loss = val_loss
            self.save_checkpoint(model)
        elif val_loss > self.best_loss - self.min_delta:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_loss = val_loss
            self.save_checkpoint(model)
            self.counter = 0

    def save_checkpoint(self, model):
        torch.save(model.state_dict(), self.path)

class PPGDataset(Dataset):
    def __init__(self, data_tensor):
        self.data = data_tensor

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]

class ConvAutoencoder(nn.Module):
    def __init__(self, latent_dim=8):
        super(ConvAutoencoder, self).__init__()
        self.encoder = nn.Sequential(
            nn.Conv1d(1, 16, kernel_size=7, stride=2, padding=3),
            nn.ReLU(),
            nn.Conv1d(16, 32, kernel_size=5, stride=2, padding=2),
            nn.ReLU(),
            nn.Conv1d(32, 64, kernel_size=5, stride=2, padding=2),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(64 * 13, latent_dim)
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 64 * 13),
            nn.Unflatten(1, (64, 13)),
            nn.ConvTranspose1d(64, 32, kernel_size=5, stride=2, padding=2, output_padding=0),
            nn.ReLU(),
            nn.ConvTranspose1d(32, 16, kernel_size=5, stride=2, padding=2, output_padding=1),
            nn.ReLU(),
            nn.ConvTranspose1d(16, 1, kernel_size=7, stride=2, padding=3, output_padding=1),
        )

    def forward(self, x):
        latent = self.encoder(x)
        reconstructed = self.decoder(latent)
        return reconstructed, latent

def train_autoencoder(train_loader, val_loader, device, PPGaugmenter, latent_dim=8, epochs=100):
    model = ConvAutoencoder(latent_dim=latent_dim).to(device)
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.MSELoss()
    early_stopping = EarlyStopping(patience=10, path='best_model.pt')

    cfg = ContrastiveConfig(alpha=0.1, temperature=0.3)
    
    # Intuitive relative importance weights (no massive arbitrary multipliers)
    w_deriv = 1.0
    w_pulse = 1.0
    w_contrast = cfg.alpha

    train_losses = []
    val_losses = []
    
    # Variables to store initial loss scales for dynamic normalization
    init_loss_d, init_loss_p, init_loss_c = None, None, None

    for epoch in range(epochs):
        model.train()
        train_loss = 0
        for batch in train_loader:
            batch = batch.to(device)
            d1, d2 = PPGaugmenter(batch)
            padder = torch.zeros(len(batch), 1, 1, device=device)
            batch_d = torch.diff(batch, n=1, dim=-1, prepend=padder)

            optimizer.zero_grad()
            recon_d, _ = model(batch_d)
            _, z1 = model(d1)
            _, z2 = model(d2)

            loss_d = criterion(recon_d, batch_d)
            loss_p = criterion(torch.cumsum(recon_d, dim=2), batch)
            loss_c = ntxent_loss(z1, z2, temperature=cfg.temperature)

            # Initialize normalizers on the very first iteration
            if init_loss_d is None:
                init_loss_d = loss_d.item()
                init_loss_p = loss_p.item()
                init_loss_c = loss_c.item()

            # Dynamically normalize each loss by its initial scale
            norm_d = loss_d / (init_loss_d + 1e-8)
            norm_p = loss_p / (init_loss_p + 1e-8)
            norm_c = loss_c / (init_loss_c + 1e-8)

            loss_total = (w_deriv * norm_d) + (w_pulse * norm_p) + (w_contrast * norm_c)

            loss_total.backward()
            optimizer.step()
            train_loss += loss_total.item()

        model.eval()
        val_loss = 0
        with torch.no_grad():
            for batch in val_loader:
                batch = batch.to(device)
                d1, d2 = PPGaugmenter(batch)
                padder = torch.zeros(len(batch), 1, 1, device=device)
                batch_d = torch.diff(batch, n=1, dim=-1, prepend=padder)

                recon_d, _ = model(batch_d)
                _, z1 = model(d1)
                _, z2 = model(d2)

                loss_d = criterion(recon_d, batch_d)
                loss_p = criterion(torch.cumsum(recon_d, dim=2), batch)
                loss_c = ntxent_loss(z1, z2, temperature=cfg.temperature)

                norm_d = loss_d / (init_loss_d + 1e-8)
                norm_p = loss_p / (init_loss_p + 1e-8)
                norm_c = loss_c / (init_loss_c + 1e-8)

                loss_total = (w_deriv * norm_d) + (w_pulse * norm_p) + (w_contrast * norm_c)
                val_loss += loss_total.item()

        avg_val_loss = val_loss / len(val_loader)
        early_stopping(avg_val_loss, model)
        if early_stopping.early_stop:
            print("Early stopping triggered during autoencoder training.")
            break

    model.load_state_dict(torch.load('best_model.pt'))
    return model

def cluster_pulses(latent_features, raw_data, k_range=range(5, 12)):
    best_k = k_range[0]
    max_silhouette = -1
    scores = []
    inertias = []
    print("\nAssessing optimal number of clusters...")
    
    for k in k_range:
        kmedoids = KMedoids(n_clusters=k, random_state=42, method='alternate', init='k-medoids++').fit(latent_features)
        score = silhouette_score(latent_features, kmedoids.labels_)
        scores.append(score)
        inertia = kmedoids.inertia_
        inertias.append(inertia)
        print(f"K={k}, Inertia: {inertia:.4f}, Silhouette Score: {score:.4f}")

        if score > max_silhouette and k > 3:
            max_silhouette = score
            best_k = k

    final_kmedoids = KMedoids(n_clusters=best_k, random_state=42).fit(latent_features)
    library_pulses = raw_data[final_kmedoids.medoid_indices_]

    return best_k, library_pulses, scores, inertias, final_kmedoids.labels_

def plot_mosaic_dashboard(k_range, best_k, silhouette_scores, inertias, pulse_library):
    fig, axes = plt.subplots(nrows=3, ncols=math.ceil((best_k + 1) / 3), figsize=(12, 10))
    axes_flat = axes.flatten()

    ax_metrics = axes_flat[0]
    k_list = list(k_range)
    color_sil = 'tab:blue'
    ax_metrics.set_xlabel('K')
    ax_metrics.set_ylabel('Silhouette', color=color_sil)
    ax_metrics.plot(k_list, silhouette_scores, marker='o', color=color_sil, label='Sil.')
    ax_metrics.tick_params(axis='y', labelcolor=color_sil)

    ax_inertia = ax_metrics.twinx()
    color_ine = 'tab:red'
    ax_inertia.set_ylabel('Inertia', color=color_ine)
    ax_inertia.plot(k_list, inertias, marker='s', color=color_ine, label='Ine.')
    ax_inertia.tick_params(axis='y', labelcolor=color_ine)

    ax_metrics.set_title("Clustering Metrics", fontweight='bold')
    ax_metrics.grid(True, alpha=0.3)

    for i in range(best_k):
        ax = axes_flat[i + 1]
        if i < len(pulse_library):
            ax.plot(pulse_library[i], color='teal', linewidth=2)
            ax.set_title(f"Library Template {i+1}", fontsize=10)
            ax.set_ylim(-0.1, 1.1)
            ax.grid(alpha=0.2)
        else:
            ax.text(0.5, 0.5, 'No Data', ha='center')
            ax.axis('off')

    plt.suptitle("PPG Signal Quality Assessment: Library Extraction Summary", fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.show()

def run_clustering_pipeline(waveforms, latent_dim=8, epochs=100, k_range=range(6, 13)):
    """
    Runs contrastive autoencoder training and K-Medoids clustering directly on standardized waveforms.
    """
    train_indices, val_indices = train_test_split(np.arange(len(waveforms)), test_size=0.1, random_state=42)

    cfg = PPGAugmentConfig(
        max_shift=2, p_shift=0.8,
        max_warp=0.02, p_warp=0.2,
        p_smooth=0.6, smooth_kernel=7, smooth_sigma=1.2,
        p_noise=0.4, noise_std=0.002,
        dppg_smooth_before_diff=True,
        dppg_smooth_kernel=7, dppg_smooth_sigma=1.2,
        dppg_robust_q=0.98,
    )
    augmenter = PPGContrastiveViewGenerator(cfg)

    train_tensor = torch.tensor(waveforms[train_indices], dtype=torch.float32).unsqueeze(1)
    val_tensor = torch.tensor(waveforms[val_indices], dtype=torch.float32).unsqueeze(1)
    all_tensor = torch.tensor(waveforms, dtype=torch.float32).unsqueeze(1)

    train_loader = DataLoader(PPGDataset(train_tensor), batch_size=128, shuffle=True)
    val_loader = DataLoader(PPGDataset(val_tensor), batch_size=128, shuffle=False)
    full_loader = DataLoader(PPGDataset(all_tensor), batch_size=128, shuffle=False)

    print("Training autoencoder...")
    model = train_autoencoder(train_loader, val_loader, device, augmenter, latent_dim=latent_dim, epochs=epochs)

    model.eval()
    all_latent = []
    with torch.no_grad():
        for batch in full_loader:
            _, latent = model(batch.to(device))
            all_latent.append(latent.cpu().numpy())
    latent_space = np.vstack(all_latent)

    scaler = StandardScaler()
    latent_scaled = scaler.fit_transform(latent_space)

    print("Running K-Medoids clustering...")
    best_k, pulse_library, silhouette_scores, inertias, labels = cluster_pulses(latent_scaled, waveforms, k_range)

    print(f"\nBest K identified: {best_k}")
    plot_mosaic_dashboard(k_range, best_k, silhouette_scores, inertias, pulse_library)

    return best_k, pulse_library, labels, latent_scaled