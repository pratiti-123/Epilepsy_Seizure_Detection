#------------------------------
# 1) VAE
# -----------------------------
class VAE(nn.Module):
    def __init__(self, input_dim, latent_dim=60):
        super(VAE, self).__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 128), nn.ReLU(),
            nn.Linear(128, 64), nn.ReLU()
        )

        self.fc_mu = nn.Linear(64, latent_dim)
        self.fc_logvar = nn.Linear(64, latent_dim)
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 64), nn.ReLU(),
            nn.Linear(64, 128), nn.ReLU(),
            nn.Linear(128, input_dim)
        )
       # torch.manual_seed(seed)

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, x):
        h = self.encoder(x)
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        z = self.reparameterize(mu, logvar)
        recon = self.decoder(z)
        return recon, mu, logvar, z


def vae_loss(recon_x, x, mu, logvar, kl_weight=0.05):
        recon_loss = F.mse_loss(recon_x, x, reduction="mean")
        kl_loss = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
        return recon_loss + kl_weight * kl_loss

def train_vae(model, dataloader, epochs, lr, wd,seed=42, device=DEVICE):

    reset_all_seeds(seed=42)
    opt = optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    model.to(device); model.train()
    for _ in range(epochs):
        for xb, _ in dataloader:
          xb = xb.to(device)
          opt.zero_grad()
          recon, mu, logvar, z = model(xb)
          loss = vae_loss(recon, xb, mu, logvar)
          loss.backward(); opt.step()
    return model


# -----------------------------
# 2) SAE
# -----------------------------
class SAE(nn.Module):
    def __init__(self, input_dim, latent_dim=60):
        super(SAE, self).__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, latent_dim), nn.ReLU()
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, input_dim)
        )

    def forward(self, x):
        z = self.encoder(x)
        recon = self.decoder(z)
        return recon, z

def train_sae(model, dataloader, epochs, lr, wd,
              denoise=False, noise_std=0.1, seed=42,device=DEVICE):
    # set seed inside for reproducibility
    reset_all_seeds(seed=42)

    opt = optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    model.to(device); model.train()
    for _ in range(epochs):
        for xb, _ in dataloader:
            xb = xb.to(device)
            inp = xb + torch.randn_like(xb) * noise_std if denoise else xb
            opt.zero_grad()
            recon, z = model(inp)
            loss = F.mse_loss(recon, xb, reduction="mean")
            loss.backward(); opt.step()
    return model

