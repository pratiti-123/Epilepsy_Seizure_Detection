# Epilepsy_Seizure_Detection

This repository implements deep learning autoencoders (VAE, SAE, VSAE, StackedAE, DenoisingAE) with Random Forest for epileptic seizure detection.

## Structure
- `main.py` → Entry point 
- `src/baseline_models.py` → Baseline models(SAE,VAE)
- `src/comparison_models.py` → Other models include StackedAE and Denoising AE
- `src/evaluation_with_diagrams.py` → Metrics, CV, Final testing, robustness tests
- `src/diagrams.py` → Diagrams include Extensibility 
- `src/utils.py` → Helper utilities (seed reset, latent extraction,RF classifier,Hyperparameter)
- `src/data_loader.py` → Data loading & preprocessing
- `requirements.txt` → Dependencies

## Usage
1. Place dataset in `data/` folder (e.g., `Epileptic Seizure Recognition.csv`).

