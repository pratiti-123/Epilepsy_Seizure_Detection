

#------------------------------
# 3) VSAE MODEL
# -----------------------------

class VSAE(nn.Module):
    def __init__(self, input_dim, latent_dim=60):
        super(VSAE, self).__init__()
        # Encoder
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 128), nn.ReLU(),
            nn.Linear(128, 64), nn.ReLU()
        )
        self.fc_mu = nn.Linear(64, latent_dim)
        self.fc_logvar = nn.Linear(64, latent_dim)

        # Decoder
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 64), nn.ReLU(),
            nn.Linear(64, 128), nn.ReLU(),
            nn.Linear(128, input_dim)
        )

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, x):
        h = self.encoder(x)
        mu, logvar = self.fc_mu(h), self.fc_logvar(h)
        z = self.reparameterize(mu, logvar)
        recon = self.decoder(z)
        return recon, mu, logvar, z

# -----------------------------
#  VSAE Loss
# -----------------------------
def vsae_loss(recon_x, x, mu, logvar,
              kl_weight=0.05, sparse_weight=0.001):
    recon_loss = F.mse_loss(recon_x, x, reduction="mean")
    kl_loss = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
    sparse_loss = torch.mean(torch.abs(mu))
    return recon_loss + kl_weight * kl_loss + sparse_weight * sparse_loss

# -----------------------------
#  Training function
# -----------------------------
def train_vsae(model, dataloader, epochs, lr, wd,
               kl_weight=0.05, sparse_weight=0.001,
               denoise=False, noise_std=0.1, seed=42, device=DEVICE):

    reset_all_seeds(seed=42)
    opt = optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    model.to(device)
    model.train()

    for _ in range(epochs):
        for xb, _ in dataloader:
            xb = xb.to(device)
            inp = xb + torch.randn_like(xb) * noise_std if denoise else xb
            opt.zero_grad()
            recon, mu, logvar, z = model(inp)
            loss = vsae_loss(recon, xb, mu, logvar,
                             kl_weight=kl_weight, sparse_weight=sparse_weight)
            loss.backward()
            opt.step()
    return model
