pip install lime

import random, os
import json
import joblib
import numpy as np
import pandas as pd
import torch,sympy
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
import shap
import lime
import lime.lime_tabular
import matplotlib.pyplot as plt
from scipy import stats
from statsmodels.stats.power import TTestPower
from sklearn.metrics import classification_report
from sklearn.metrics import precision_recall_curve
from sklearn.metrics import average_precision_score
from sklearn.metrics import roc_curve,auc, roc_auc_score
from sklearn.calibration import calibration_curve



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


# Load data (UCI epileptic)
# -----------------------------
df = pd.read_csv('Epileptic Seizure Recognition.csv')
df = df.loc[:, ~df.columns.str.contains('^Unnamed')]
X = df.drop(columns=['y']).values
y = (df['y'].values == 1).astype(int)




# Train/holdout split
# -----------------------------
RNG_SEED = 42
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=RNG_SEED
)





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

#------------------------------
# 3) VSAE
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



# Models to run
# -----------------------------
models_to_run = [
    ("VSAE", "vsae"),
    ("VAE", "vae"),
    ("SAE", "sae"),
]


# -----------------------------
# 10-Fold CV on training set (Deterministic)
# -----------------------------
all_cv_results = {}
all_holdout_results = {}

skf = StratifiedKFold(n_splits=CV_SPLITS, shuffle=True, random_state=RNG_SEED)

for model_name, model_key in models_to_run:
    print(f"\n==== 10-Fold CV: {model_name} ====")
    cv_metrics = {"acc": [], "f1": [], "precision": [], "recall": []}

    for fold, (tr_idx, val_idx) in enumerate(skf.split(X_train, y_train), start=1):
        # -----------------------------
        # Fold-specific reproducibility
        # -----------------------------
        np.random.seed(RNG_SEED + fold)
        torch.manual_seed(RNG_SEED + fold)
        """
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(RNG_SEED + fold)
          """

        # Split data
        X_tr_raw, X_val_raw = X_train[tr_idx], X_train[val_idx]
        y_tr, y_val = y_train[tr_idx], y_train[val_idx]

        # Scale per fold
        scaler = StandardScaler()
        X_tr = scaler.fit_transform(X_tr_raw)
        X_val = scaler.transform(X_val_raw)

        # DataLoader with shuffle
        ds = TensorDataset(torch.tensor(X_tr, dtype=torch.float32),
                           torch.tensor(y_tr, dtype=torch.long))
        dl = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=True,
                        generator=torch.Generator().manual_seed(RNG_SEED + fold))

        # -----------------------------
        # Instantiate & train model
        # -----------------------------
        if model_key == 'vsae':
            model = VSAE(input_dim=X.shape[1], latent_dim=LATENT_DIM)
            model = train_vsae(model, dl, epochs=CV_EPOCHS, lr=LEARNING_RATE,
                               wd=WEIGHT_DECAY, kl_weight=0.05,
                               sparse_weight=0.001, denoise=False, device=DEVICE)
        elif model_key == 'vae':
            model = VAE(input_dim=X.shape[1], latent_dim=LATENT_DIM)
            model = train_vae(model, dl, epochs=CV_EPOCHS, lr=LEARNING_RATE,
                              wd=WEIGHT_DECAY, device=DEVICE)
        elif model_key == 'sae':
            model = SAE(input_dim=X.shape[1], latent_dim=LATENT_DIM)
            model = train_sae(model, dl, epochs=CV_EPOCHS, lr=LEARNING_RATE,
                              wd=WEIGHT_DECAY, denoise=False, device=DEVICE)
        else:
            raise ValueError(model_key)

        # -----------------------------
        # Extract latent features
        # -----------------------------
        latent_tr = get_latents_generic(model, X_tr, model_key, device=DEVICE)
        latent_val = get_latents_generic(model, X_val, model_key, device=DEVICE)

        # -----------------------------
        # Evaluate RF on latent features
        # -----------------------------
        metrics_dict, _ = eval_RF(latent_tr, y_tr, latent_val, y_val,
                                  random_state=RNG_SEED + fold)

        # Store fold metrics
        for k in cv_metrics:
            cv_metrics[k].append(metrics_dict[k])

        # Print per-fold metrics
        print(f"Fold {fold}: Acc={metrics_dict['acc']:.4f}, "
              f"F1={metrics_dict['f1']:.4f}, "
              f"Prec={metrics_dict['precision']:.4f}, "
              f"Rec={metrics_dict['recall']:.4f}")

    # -----------------------------
    # Summarize CV after all folds
    # -----------------------------
    print(f"\n-- {model_name} CV Summary --")
    for k, vals in cv_metrics.items():
        print(f"{k.upper()}: {np.mean(vals):.4f} ± {np.std(vals):.4f}")
    all_cv_results[model_name] = cv_metrics

    # -----------------------------
    # Fold-level power analysis against chance (0.5)
    # -----------------------------
    fold_acc = cv_metrics['acc']
    n_folds = len(fold_acc)
    mean_acc = np.mean(fold_acc)
    sd_acc = np.std(fold_acc, ddof=1)
    chance_level = 0.5

    # Avoid division by zero
    if sd_acc > 0:
        cohens_d = (mean_acc - chance_level) / sd_acc
        t_val = (mean_acc - chance_level) / (sd_acc / np.sqrt(n_folds))
        p_val = stats.t.sf(np.abs(t_val), df=n_folds-1) * 2
        power_analysis = TTestPower()
        power = power_analysis.solve_power(effect_size=cohens_d, nobs=n_folds, alpha=0.05,
                                          alternative='two-sided')
    else:
        cohens_d = t_val = p_val = power = float('nan')

    print(f"\n-- {model_name} Fold-Level Power Analysis --")
    print(f"Mean accuracy: {mean_acc:.4f} ± {sd_acc:.4f} (n={n_folds} folds)")
    print(f"Cohen's d (fold-level effect size) = {cohens_d:.2f}")
    print(f"t-value = {t_val:.2f}, p-value = {p_val:.3e}")
    print(f"Statistical power = {power:.2f}\n")




# Models to compare
# -----------------------------
models_to_compare = [
    ("VSAE", "vsae"),
    ("VAE", "vae"),
    ("SAE", "sae"),
    ("StackedAE", "stacked"),
    ("DenoisingAE", "denoising"),

]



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


# -----------------------------
# FINAL Evaluation
# -----------------------------

from sklearn.calibration import calibration_curve, CalibratedClassifierCV

last_y_test_pred = None


X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RNG_SEED, stratify=y
)

scaler_final = StandardScaler()
X_train_scaled = scaler_final.fit_transform(X_train)
X_test_scaled  = scaler_final.transform(X_test)

FINAL_RUN_SEEDS = [0, 1, 2, 3, 4]

for model_name, model_key in models_to_compare:
    print(f"\n==== Final training & testing eval for {model_name} ====")

    run_metrics, run_preds, run_targets = [], [], []

    for seed in FINAL_RUN_SEEDS:
        g = reset_all_seeds(seed)

        # dataloader
        ds_full = TensorDataset(torch.tensor(X_train_scaled, dtype=torch.float32),
                                torch.tensor(y_train, dtype=torch.long))
        dl_full = DataLoader(ds_full, batch_size=BATCH_SIZE, shuffle=True, generator=g)

        # ------------------ model training ------------------
        if model_key == 'vsae':
            model_f = VSAE(input_dim=X.shape[1], latent_dim=LATENT_DIM)

            model_f = train_vsae(model_f, dl_full, epochs=FINAL_EPOCHS,
                                 lr=LEARNING_RATE, wd=WEIGHT_DECAY)


        elif model_key == 'vae':
            model_f = VAE(input_dim=X.shape[1], latent_dim=LATENT_DIM)
            model_f = train_vae(model_f, dl_full, epochs=FINAL_EPOCHS,
                                lr=LEARNING_RATE, wd=WEIGHT_DECAY)
        elif model_key == 'sae':
            model_f = SAE(input_dim=X.shape[1], latent_dim=LATENT_DIM)
            model_f = train_sae(model_f, dl_full, epochs=FINAL_EPOCHS,
                                lr=LEARNING_RATE, wd=WEIGHT_DECAY, denoise=False)
        elif model_key == 'stacked':
            model_f = StackedAE(input_dim=X.shape[1], latent_dim=LATENT_DIM)
            model_f = train_stacked(model_f, dl_full, epochs=FINAL_EPOCHS,
                                    lr=LEARNING_RATE, wd=WEIGHT_DECAY, denoise=False)
        elif model_key == 'denoising':
            model_f = SAE(input_dim=X.shape[1], latent_dim=LATENT_DIM)
            model_f = train_dae(model_f, dl_full, epochs=FINAL_EPOCHS,
                                lr=LEARNING_RATE, wd=WEIGHT_DECAY)
        else:
            raise ValueError(model_key)

        # ------------------ feature extraction ------------------
        features_train = get_latents_generic(model_f, X_train_scaled, model_key, device=DEVICE)
        features_test  = get_latents_generic(model_f, X_test_scaled,  model_key, device=DEVICE)

        # final classifier
        clf_final = RandomForestClassifier(
            n_estimators=300,
            class_weight="balanced",
            random_state=seed,
            n_jobs=-1
        )
        clf_final.fit(features_train, y_train)
        y_test_pred = clf_final.predict(features_test)

        # store metrics
        run_metrics.append({
            "acc": accuracy_score(y_test, y_test_pred),
            "f1": f1_score(y_test, y_test_pred),
            "precision": precision_score(y_test, y_test_pred),
            "recall": recall_score(y_test, y_test_pred)
        })
        run_preds.append(y_test_pred)
        run_targets.append(y_test)

    # ------------------ aggregate results ------------------
    accs = [m["acc"] for m in run_metrics]
    f1s  = [m["f1"] for m in run_metrics]
    precs= [m["precision"] for m in run_metrics]
    recs = [m["recall"] for m in run_metrics]

    #print(f"Holdout metrics ({len(FINAL_RUN_SEEDS)} runs):")
    print(f"Accuracy: {np.mean(accs):.4f} ± {np.std(accs):.4f}")
    print(f"F1:       {np.mean(f1s):.4f} ± {np.std(f1s):.4f}")
    print(f"Precision:{np.mean(precs):.4f} ± {np.std(precs):.4f}")
    print(f"Recall:   {np.mean(recs):.4f} ± {np.std(recs):.4f}")

    # pick median run (by accuracy) for plots
    median_idx = np.argsort(accs)[len(accs)//2]
    y_test_pred = run_preds[median_idx]
    last_y_test_pred = y_test_pred


    if model_key == "vsae":
        from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
        cm = confusion_matrix(y_test, y_test_pred)
        ConfusionMatrixDisplay(cm).plot(cmap="Blues")
        plt.title("Confusion Matrix: VSAE + RF")
        plt.show()

        print("\n=== Per-class metrics (VSAE + RF) ===")
        print(classification_report(y_test, y_test_pred, target_names=["Class 0","Class 1"]))

        # Precision-Recall
        y_prob_rf = clf_final.predict_proba(features_test)[:, 1]
        precision, recall, _ = precision_recall_curve(y_test, y_prob_rf)
        plt.plot(recall, precision, label=f'AP = {average_precision_score(y_test, y_prob_rf):.2f}')
        plt.title('Precision-Recall Curve'); plt.legend(); plt.show()

        # ROC
        fpr, tpr, _ = roc_curve(y_test, y_prob_rf)
        plt.plot(fpr, tpr, label=f"AUC = {auc(fpr,tpr):.2f}")
        plt.title("ROC Curve"); plt.legend(); plt.show()


        # ---- Calibration curve ----
        from sklearn.calibration import calibration_curve, CalibratedClassifierCV
        # Get raw probabilities first
        y_prob_raw = clf_final.predict_proba(features_test)[:, 1]

        clf_cal = CalibratedClassifierCV(estimator=clf_final, method='sigmoid', cv=3)
        clf_cal.fit(features_train, y_train)
        y_prob_cal   = clf_cal.predict_proba(features_test)[:, 1]

        # Calculate ECE (Expected Calibration Error)
        def calc_ece(y_true, y_prob, n_bins=10):
          bin_boundaries = np.linspace(0, 1, n_bins + 1)
          ece = 0
          for i in range(n_bins):
            in_bin = (y_prob > bin_boundaries[i]) & (y_prob <= bin_boundaries[i+1])
            if in_bin.sum() > 0:
              bin_acc = y_true[in_bin].mean()
              bin_conf = y_prob[in_bin].mean()
              ece += np.abs(bin_acc - bin_conf) * in_bin.mean()
          return ece

        # Compare calibration
        ece_raw = calc_ece(y_test, y_prob_raw)
        ece_cal = calc_ece(y_test, y_prob_cal)
        print(f"ECE Before: {ece_raw:.4f}, After: {ece_cal:.4f}")
        # Plot calibration curves
        plt.figure(figsize=(10, 4))
        plt.subplot(1, 2, 1)
        prob_true_cal, prob_pred_cal = calibration_curve(y_test, y_prob_cal, n_bins=10)
        plt.plot(prob_pred_cal, prob_true_cal, 'o-', label=f"After (ECE: {ece_cal:.3f})")
        plt.plot([0,1], [0,1], '--', color='gray', label='Perfect')
        plt.xlabel('Mean Predicted Probability')
        plt.ylabel('Fraction of Positives')
        plt.title('Calibration Curve: VSAE + RF')
        plt.legend()
        plt.tight_layout()
        plt.show()


        # ---- Prediction intervals (first 50 samples) ----

        # Bootstrap intervals
        n_boot = 100
        boot_preds = np.array([
           clf_cal.predict_proba(features_test)[:, 1]
            for _ in range(n_boot)
        ]).T

        # Plot
        lower = np.percentile(boot_preds , 2.5, axis=1)
        upper = np.percentile(boot_preds , 97.5, axis=1)
        mean_pred = boot_preds.mean(axis=1)
        n_plot = min(50, len(features_test))
        x = np.arange(n_plot)

        plt.figure(figsize=(10,6))
        plt.fill_between(x, lower[:n_plot], upper[:n_plot], alpha=0.3, color="skyblue", label="95% CI")
        plt.plot(x, mean_pred[:n_plot], 'o-', color="blue", label="Mean prob (bootstrap)")
        plt.plot(x, y_prob_cal[:n_plot], 'x--', color="red", label="Original prob")
        plt.scatter(x, y_test[:n_plot], marker='*', color="black", s=100, label="True label")
        plt.legend()
        plt.show()



       # ---- Robustness test (Gaussian noise) ----
        np.random.seed(RNG_SEED)

        def add_noise_snr(X, snr_db):
          signal_power = np.mean(X ** 2)
          snr_linear = 10 ** (snr_db / 10)
          noise_power = signal_power / snr_linear
          noise_std = np.sqrt(noise_power)
          noise = np.random.normal(0, noise_std, X.shape)
          return X + noise

        def amplitude_scaling(X, scale_range=(0.5, 1.5)):
          scales = np.random.uniform(scale_range[0], scale_range[1], (X.shape[0], 1))
          return X * scales

        def input_masking(X, mask_rate=0.1):
          X_masked = X.copy()
          n_features = X.shape[1]
          for i in range(X.shape[0]):
            mask = np.random.binomial(1, 1 - mask_rate, n_features)
            X_masked[i] *= mask
          return X_masked

        # Evaluation Function
        #----------------------
        def evaluate_robustness(X_clean, y_true, perturb_fn, perturb_params_list, n_runs=5, name=""):
          print(f"\n=== Robustness Test: {name} ===")
          for params in perturb_params_list:
            f1_scores = []
            for _ in range(n_runs):
              X_perturbed = perturb_fn(X_clean, **params)
              features = get_latents_generic(model_f, X_perturbed, "vsae", device=DEVICE)
              y_pred = clf_final.predict(features)
              f1_scores.append(f1_score(y_true, y_pred))
            mean_f1 = np.mean(f1_scores)
            std_f1 = np.std(f1_scores)
            print(f"{name} {params} -> F1: {mean_f1:.3f} ± {std_f1:.3f}")

        # 1. Gaussian Noise at different SNRs
        snr_levels = [30, 20, 10, 5]
        evaluate_robustness(
            X_test_scaled, y_test,
            perturb_fn=add_noise_snr,
            perturb_params_list=[{"snr_db": snr} for snr in snr_levels],
            n_runs=5,
            name="Gaussian Noise"
        )
        # 2. Amplitude scaling
        scales = [(0.8, 1.2), (0.5, 1.5), (0.3, 1.7)]
        evaluate_robustness(
            X_test_scaled, y_test,
            perturb_fn=amplitude_scaling,
            perturb_params_list=[{"scale_range": s} for s in scales],
            n_runs=5,
            name="Amplitude Scaling"
        )

        # 3. Input masking
        mask_rates = [0.1, 0.2, 0.3, 0.5]
        evaluate_robustness(
            X_test_scaled, y_test,
            perturb_fn=input_masking,
            perturb_params_list=[{"mask_rate": m} for m in mask_rates],
            n_runs=5,
            name="Input Masking"
        )
        # Learning Curve (VSAE + RF)
        train_fracs = np.linspace(0.1, 1.0, 6)
        lc_scores = []
        for frac in train_fracs:
          n_sub = max(50, int(len(X_train_scaled) * frac))
          rng = np.random.default_rng(RNG_SEED + int(frac*1000))
          sub_idx = rng.choice(len(X_train_scaled), n_sub, replace=False)
          X_sub, y_sub = X_train_scaled[sub_idx], y_train[sub_idx]
          ds_sub = TensorDataset(torch.tensor(X_sub, dtype=torch.float32),torch.tensor(y_sub, dtype=torch.long))
          dl_sub = DataLoader(ds_sub, batch_size=BATCH_SIZE, shuffle=True, generator=torch.Generator().manual_seed(RNG_SEED))
          model = VSAE(input_dim=X.shape[1], latent_dim=LATENT_DIM)
          model = train_vsae(model, dl_sub, epochs=25, lr=LEARNING_RATE, wd=WEIGHT_DECAY, device=DEVICE)
          Z_sub = get_latents_generic(model, X_sub, "vsae", device=DEVICE)
          Z_test = get_latents_generic(model, X_test_scaled, "vsae", device=DEVICE)
          clf_final.fit(Z_sub, y_sub)
          y_pred = clf_final.predict(Z_test)
          lc_scores.append(accuracy_score(y_test, y_pred))

        # --- Plot Learning Curve ---
        plt.figure(figsize=(7,5))
        plt.plot(train_fracs * 100, lc_scores, marker="o", linestyle="-")
        plt.xlabel("Training Size Used (%)")
        plt.ylabel("Testing Accuracy")
        plt.title("Learning Curve (VSAE + RF)")
        plt.grid(True, alpha=0.3)
        plt.show()


        # ---- SHAP ----
        np.random.seed(RNG_SEED)
        random.seed(RNG_SEED)
        explainer = shap.TreeExplainer(clf_final)
        shapvalues = explainer.shap_values(features_test)
        if isinstance(shapvalues, list):
          shap_values_class_1 = shapvalues[1]
        elif isinstance(shapvalues, np.ndarray) and shapvalues.ndim == 3:
          shap_values_class_1 = shapvalues[:, :, 1]

        # Step 2: Rank all features by SHAP importance
        shap_sum = np.abs(shap_values_class_1).mean(axis=0)
        ranked_indices = np.argsort(shap_sum)[::-1]  # Descending order
        n=20
        top_n_indices = ranked_indices[:n].copy()
        X_train_topn = features_train[:, top_n_indices]
        X_test_topn = features_test[:, top_n_indices]

        # Step 4: Train RF on top  SHAP-ranked features

        clf_final.fit(X_train_topn, y_train)
        y_pred = clf_final.predict(X_test_topn)
        # Step 5: Display Results
        top_shap_scores = shap_sum[top_n_indices]
        top_feature_names = [f"latent_{i+1}" for i in top_n_indices]
        latent_test_top20 = features_test[:, top_n_indices]
        # Display result
        print(" SHAP-ranked feature indices:", top_n_indices)
        print(" SHAP-ranked feature names:", [f"latent_{i+1}" for i in top_n_indices])
        # Step 6: Horizontal Bar Plot
        plt.figure(figsize=(10, 6))
        plt.barh(range(len(top_shap_scores)), top_shap_scores[::-1], align='center', color='darkblue')
        plt.yticks(range(len(top_shap_scores)), [top_feature_names[i] for i in range(len(top_feature_names)-1, -1, -1)])
        plt.xlabel("Mean |SHAP Value|")
        plt.title("Top 20 SHAP-Ranked Latent Features (Horizontal View)")
        plt.tight_layout()
        plt.grid(True, axis='x', linestyle='--', alpha=0.7)
        plt.show()

        shap_values_topn = shap_values_class_1[:, top_n_indices]
        latent_test_topn = features_test[:, top_n_indices]
        # Step 5: Plot summary for top 20 features
        shap.summary_plot(shap_values_topn, latent_test_topn, feature_names=top_feature_names)
        # ---- LIME ----

        np.random.seed(RNG_SEED)
        random.seed(RNG_SEED)
        explainer_lime = lime.lime_tabular.LimeTabularExplainer(
            training_data=X_train_topn,
            feature_names=[f"latent_{i+1}" for i in top_n_indices],
            class_names=["Non-Seizure", "Epileptic Seizure"],
            mode='classification',random_state=RNG_SEED
        )

        i = 15

        exp = explainer_lime.explain_instance(X_test_topn[i], clf_final.predict_proba, num_features=10)
        exp.show_in_notebook(show_table=True)
        fig = exp.as_pyplot_figure()
        plt.title(f"LIME Explanation for Test Instance {i}")
        plt.tight_layout()
        plt.show()








