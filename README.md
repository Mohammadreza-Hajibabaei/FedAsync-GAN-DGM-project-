
# AsyncFedGAN: RL-Controlled Asynchronous Federated GAN Training on Non-IID MNIST

## Research Context and Contributions

This project implements and compares asynchronous federated training of both Generator and Discriminator networks for unconditional GANs on non-IID MNIST data partitioned across 5 heterogeneous clients. The core research question is whether a reinforcement learning policy can learn superior client mixing coefficients (α_k) compared to established heuristic baselines from the FedAsync literature.


The experiment systematically evaluates convergence via Fréchet Inception Distance (FID) computed every 10 global updates, using Inception-v3 average pool features from 1,000 real MNIST test images and 1,000 generated samples per method. This provides both quantitative FID curves and qualitative sample grids for comprehensive method comparison.

## Critical Implementation Notes

**Terminology clarification:** The method labeled \"Hinge\" throughout code, console logs, and generated charts implements our *data-weighted staleness heuristic*. Complete experiments require `NUM_GLOBAL_UPDATES = 1000` (typically 5-10 hours on modern GPU); for development/testing, reduce to 10-20 updates in the config section.

**Non-IID data partitioning** follows a label-skew protocol realistic for federated settings: each client receives approximately 70% of its training data from two client-specific primary digit classes (selected deterministically) and the remaining 30% drawn proportionally from the other 8 classes. This ensures statistical heterogeneity across clients while preventing degenerate single-class local datasets.

**Asynchronous training protocol** adheres to the FedAsync convex mixing template. Each global update randomly selects one client, which performs one complete local epoch of GAN training using alternating discriminator (3 steps) and generator (6 steps) updates per batch. The server then performs parameter mixing via `w_global ← (1-α_k)·w_global + α_k·w_client^local`, where the mixing coefficient α_k ∈ (0,1] varies by method.

## Method-Specific Mixing Coefficients α_k

The six heuristic baselines implement established FedAsync-style staleness compensation:

- **Data-weighted** (code label: \"Hinge\"): `α_k = α × 1/(1+τ_k) × (n_k/¯n)` combines linear staleness decay with data size normalization, where τ_k counts server updates since client k's last synchronization and n_k denotes client dataset size
- **FedAsync-Constant** (two variants): `α_k = α` with fixed hyperparameters α = 0.2 and α = 0.5
- **FedAsync-Polynomial** (two variants): `α_k = α × (τ_k+1)^(-0.5)` applies polynomial staleness decay with α ∈ {0.2, 0.5}

Our **proposed RL method** maintains independent policies for generator and discriminator mixing coefficients α_k^G and α_k^D. Each policy receives state vector `[staleness_τ_k, direction_cosine]` where direction cosine measures alignment between the client's parameter update and recent global server trajectory. The fairness-aware reward is `-(mean_client_loss + loss_spread)` encouraging both accuracy and client balance. Policies use simple 2-layer MLPs (32 hidden units) mapping to [0, RL_MAX_ACTION=1.0] via sigmoid scaling.

## Repository Structure and Reproduction Protocol

The primary experiment resides in `async_fedgan.ipynb`, sequentially executing all 7 federated configurations and automatically generating the FID evolution plot (`async_fedgan_fid_all_methods.png`) plus method-specific final sample grids (`async_fedgan_samples_[METHOD].png`). The centralized non-federated baseline appears in `centralized_gan.ipynb`.

**Complete reproduction workflow:**
```bash
# Install dependencies
pip install torch torchvision scipy matplotlib numpy

# Run federated experiments (7 methods, ~5-10 hours GPU)
python async_fedgan_main.py

# Run centralized baseline (~1.5 hours)
python centralized_gan.py
```

Console output provides detailed per-update diagnostics including L2-norms `||w(t+1)-w_k(t)||_2` after each mixing operation, computed α_k values, RL rewards (warm-up phase hidden with NaN prefix), and FID evaluations. All visualizations save automatically to the working directory.

## Expected Results and Validation

**Final FID scores** (lower values indicate superior sample quality):
```
Centralized Training:        34.4  
RL-based AsyncFedGAN:        51.4  
FedAsync-Constant (α=0.2):   56.2
FedAsync-Polynomial (α=0.2): 53.7
Data-weighted (α=0.2):       57.9
FedAsync-Constant (α=0.5):   78.1
FedAsync-Polynomial (α=0.5): 62.5
Data-weighted (α=0.5):       78.7
```

**Qualitative observations** confirm quantitative trends: centralized training produces the sharpest, most realistic digits; RL generates the strongest federated samples; FedAsync-Polynomial-0.5,α=0.2 emerges as the top heuristic competitor.

## Configuration Parameters and Ablation

Critical hyperparameters appear at the script tops for easy modification:
```
NUM_CLIENTS = 5                    # Fixed for this experiment
NUM_GLOBAL_UPDATES = 1000          # Reduce to 10 for testing
LOCAL_BATCH_SIZE = 64              # Reduce to 32 if CUDA OOM
GEN_LR = DISC_LR = 0.0002          # Standard GAN hyperparameters
FID_NUM_REAL = FID_NUM_FAKE = 1000 # Reduce to 500 for faster eval
POLY_A = 0.5                       # Polynomial decay exponent
RL_MAX_ACTION = 1.0                # RL policy output scaling
```

**Common troubleshooting:**
- CUDA memory exhaustion: reduce `LOCAL_BATCH_SIZE` to 32
- Slow FID computation: reduce `FID_NUM_REAL/FID_NUM_FAKE` to 500  
- Missing dependencies: `pip install torchvision scipy`

**Perfect reproducibility** guaranteed through fixed random seeds `torch.manual_seed(42)` and `np.random.seed(42)`, controlling client selection, data shuffling, model initialization, and all other stochasticity.
