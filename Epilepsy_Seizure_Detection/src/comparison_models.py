#------------------------------
# Stacked AE
# -----------------------------
class StackedAE(nn.Module):
    def __init__(self, input_dim, latent_dim=60):
        super(StackedAE, self).__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 256), nn.ReLU(),
            nn.Linear(256, 128), nn.ReLU(),
            nn.Linear(128, latent_dim), nn.ReLU()
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 128), nn.ReLU(),
            nn.Linear(128, 256), nn.ReLU(),
            nn.Linear(256, input_dim)   # add nn.Sigmoid() if data ∈ [0,1]
        )

    def forward(self, x):
        z = self.encoder(x)
        recon = self.decoder(z)
        return recon, z


def train_stacked(model, dataloader, epochs, lr, wd, device=DEVICE, denoise=False, noise_std=0.1, seed=42):
    # set seed inside
    reset_all_seeds(seed=42)

    opt = optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    model.to(device); model.train()

    for epoch in range(epochs):
        for xb, _ in dataloader:
            xb = xb.to(device)
            inp = xb + torch.randn_like(xb) * noise_std if denoise else xb
            opt.zero_grad()
            recon, z = model(inp)
            loss = F.mse_loss(recon, xb, reduction="mean")
            loss.backward()
            opt.step()
    return model



# -----------------------------
#  DenoisingAE
# -----------------------------
class DenoisingAE(nn.Module):
    def __init__(self, input_dim, latent_dim=60):
        super(DenoisingAE, self).__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 128), nn.ReLU(),
            nn.Linear(128, latent_dim), nn.ReLU()
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 128), nn.ReLU(),
            nn.Linear(128, input_dim)
        )
    def forward(self, x):
        z = self.encoder(x)
        return self.decoder(z), z

def train_dae(model, dataloader, epochs, lr, wd, device=DEVICE, noise_std=0.1, seed=RNG_SEED):
    reset_all_seeds(seed=42)
    opt = optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    model.to(device).train();

    for _ in range(epochs):
        for xb, _ in dataloader:
            xb = xb.to(device)
            noise=torch.randn_like(xb)*noise_std
            inp = xb + noise
            opt.zero_grad(); recon, z = model(inp)
            loss = F.mse_loss(recon, xb); loss.backward(); opt.step()
    return model