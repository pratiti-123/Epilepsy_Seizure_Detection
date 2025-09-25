def reset_all_seeds(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    #torch.cuda.manual_seed(seed)
    #torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    return torch.Generator().manual_seed(seed)

# -----------------------------
# Hyperparameters
# -----------------------------
LATENT_DIM     = 60
CV_SPLITS      = 10
CV_EPOCHS      = 20
FINAL_EPOCHS   = 25
BATCH_SIZE     = 64
LEARNING_RATE  = 1e-3
WEIGHT_DECAY   = 1e-5




# Models to run
# -----------------------------
models_to_run = [
    ("VSAE", "vsae"),
    ("VAE", "vae"),
    ("SAE", "sae"),
]

# Models to compare
# -----------------------------
models_to_compare = [
    ("VSAE", "vsae"),
    ("VAE", "vae"),
    ("SAE", "sae"),
    ("StackedAE", "stacked"),
    ("DenoisingAE", "denoising"),

]

# -----------------------------
# RF evaluation helper
# -----------------------------
def eval_RF(Z_train, y_train, Z_val, y_val,random_state=None):

    clf = RandomForestClassifier(
    n_estimators=300,
    max_depth=None,
    min_samples_split=2,
    min_samples_leaf=1,
    class_weight="balanced",
    random_state=random_state,
    n_jobs=-1
    )

    clf.fit(Z_train, y_train)
    y_pred = clf.predict(Z_val)
    return {
        "acc": accuracy_score(y_val, y_pred),
        "f1": f1_score(y_val, y_pred),
        "precision": precision_score(y_val, y_pred),
        "recall": recall_score(y_val, y_pred)
    }, clf



def get_latents_generic(model, X_np, model_type, device=DEVICE):
    model.eval()
    X_t = torch.tensor(X_np, dtype=torch.float32).to(device)

    with torch.no_grad():
        if model_type in ['vae', 'vsae']:
            _, mu, _, _ = model(X_t)
            return mu.detach().cpu().numpy()
        else:  # SAE
            _, z = model(X_t)
            return z.detach().cpu().numpy()
