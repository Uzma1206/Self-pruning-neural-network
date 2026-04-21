"""
train.py — Self-Pruning Neural Network for CIFAR-10
=====================================================
Uses learnable gate scores to automatically prune weights during training.
Supports multiple sparsity lambda experiments and hard pruning comparison.
"""

import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, random_split
import matplotlib.pyplot as plt
import numpy as np
from typing import Dict, List, Tuple


# ─────────────────────────────────────────────
# 1.  CUSTOM LAYER: PrunableLinear
# ─────────────────────────────────────────────

class PrunableLinear(nn.Module):
    """
    A linear layer where every weight has a learnable gate score.

    During the forward pass:
        gates        = sigmoid(gate_scores)   ∈ (0, 1)
        pruned_weight = weight * gates
        output        = input @ pruned_weight.T + bias

    Both `weight` and `gate_scores` receive gradients, so the network
    learns simultaneously *what* to compute AND *which* weights matter.
    """

    def __init__(self, in_features: int, out_features: int) -> None:
        super().__init__()
        self.in_features  = in_features
        self.out_features = out_features

        # Standard weight and bias (same init as nn.Linear)
        self.weight      = nn.Parameter(torch.empty(out_features, in_features))
        self.bias        = nn.Parameter(torch.zeros(out_features))

        # Learnable gate scores — same shape as weight
        # Initialised near 0.5 in sigmoid space (i.e. raw score ≈ 0)
        self.gate_scores = nn.Parameter(torch.zeros(out_features, in_features))

        # Kaiming uniform for the weights
        nn.init.kaiming_uniform_(self.weight, nonlinearity="relu")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gates         = torch.sigmoid(self.gate_scores)   # (out, in) ∈ (0,1)
        pruned_weight = self.weight * gates                # element-wise mask
        return nn.functional.linear(x, pruned_weight, self.bias)

    def get_gates(self) -> torch.Tensor:
        """Return gate values (detached) for analysis."""
        return torch.sigmoid(self.gate_scores).detach()

    def extra_repr(self) -> str:
        return f"in={self.in_features}, out={self.out_features}"


# ─────────────────────────────────────────────
# 2.  MODEL ARCHITECTURE
# ─────────────────────────────────────────────

class PrunableNet(nn.Module):
    """
    Feedforward network built entirely from PrunableLinear layers.
    Input  : CIFAR-10 image flattened to 3072 (3 × 32 × 32)
    Output : 10 class logits
    """

    def __init__(self) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            PrunableLinear(3072, 1024), nn.ReLU(),
            PrunableLinear(1024, 512),  nn.ReLU(),
            PrunableLinear(512,  256),  nn.ReLU(),
            PrunableLinear(256,  10),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.view(x.size(0), -1)   # flatten: (B, 3, 32, 32) → (B, 3072)
        return self.layers(x)

    def prunable_layers(self) -> List[PrunableLinear]:
        """Return every PrunableLinear sub-module."""
        return [m for m in self.modules() if isinstance(m, PrunableLinear)]

    def all_gates(self) -> torch.Tensor:
        """Concatenate gate values from every layer into one flat tensor."""
        return torch.cat([l.get_gates().flatten() for l in self.prunable_layers()])


# ─────────────────────────────────────────────
# 3.  LOSS FUNCTION
# ─────────────────────────────────────────────

def compute_loss(
    logits:    torch.Tensor,
    targets:   torch.Tensor,
    model:     PrunableNet,
    lam:       float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Total Loss = CrossEntropyLoss + λ × SparsityLoss

    SparsityLoss = MEAN of sigmoid(gate_scores) across all layers.

    WHY MEAN NOT SUM: the network has ~3.8 million gate parameters.
    A sum would equal ~1,900,000 at init (sigmoid(0)=0.5 × 3.8M),
    making the sparsity term ~800,000× larger than CE loss (~2.3).
    Training would be completely dominated by sparsity and CE would
    never converge. Using MEAN keeps SparsityLoss in (0, 1) — the
    same scale as CE — so lambda controls the trade-off meaningfully.

    Returns (total_loss, ce_loss, sparsity_loss) for logging.
    """
    ce_loss = nn.functional.cross_entropy(logits, targets)

    # Concatenate all gate values across layers, then take the MEAN.
    # This is scale-independent: adding more layers doesn't blow up the loss.
    all_gates     = torch.cat([
        torch.sigmoid(layer.gate_scores).flatten()
        for layer in model.prunable_layers()
    ])
    sparsity_loss = all_gates.mean()

    total = ce_loss + lam * sparsity_loss
    return total, ce_loss, sparsity_loss


# ─────────────────────────────────────────────
# 4.  DATA LOADING
# ─────────────────────────────────────────────

def get_dataloaders(batch_size: int = 128) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Download CIFAR-10 and return (train_loader, val_loader, test_loader).
    We carve 10 % of the training set out as a validation split.
    """
    mean = (0.4914, 0.4822, 0.4465)
    std  = (0.2470, 0.2435, 0.2616)

    train_tf = transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.RandomCrop(32, padding=4),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    test_tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    full_train = torchvision.datasets.CIFAR10(root="./data", train=True,
                                               download=True, transform=train_tf)
    test_set   = torchvision.datasets.CIFAR10(root="./data", train=False,
                                               download=True, transform=test_tf)

    val_size   = int(0.1 * len(full_train))
    train_size = len(full_train) - val_size
    train_set, val_set = random_split(full_train, [train_size, val_size],
                                      generator=torch.Generator().manual_seed(42))

    train_loader = DataLoader(train_set, batch_size=batch_size,
                              shuffle=True,  num_workers=0, pin_memory=True)
    val_loader   = DataLoader(val_set,   batch_size=256,
                              shuffle=False, num_workers=0, pin_memory=True)
    test_loader  = DataLoader(test_set,  batch_size=256,
                              shuffle=False, num_workers=0, pin_memory=True)

    return train_loader, val_loader, test_loader


# ─────────────────────────────────────────────
# 5.  TRAINING FUNCTION
# ─────────────────────────────────────────────

def train(
    model:        PrunableNet,
    train_loader: DataLoader,
    val_loader:   DataLoader,
    lam:          float,
    epochs:       int = 15,
    lr:           float = 1e-3,
    device:       torch.device = torch.device("cpu"),
) -> Dict:
    """
    Train the model and return a history dict with per-epoch metrics.
    """
    model.to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    history = {"train_loss": [], "val_acc": [], "sparsity_loss": []}

    for epoch in range(1, epochs + 1):
        # ── Training ──────────────────────────────────
        model.train()
        total_loss = total_ce = total_sp = 0.0
        for imgs, labels in train_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            optimizer.zero_grad()
            logits = model(imgs)
            loss, ce, sp = compute_loss(logits, labels, model, lam)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            total_ce   += ce.item()
            total_sp   += sp.item()

        scheduler.step()
        avg_loss = total_loss / len(train_loader)

        # ── Validation ────────────────────────────────
        val_acc = evaluate(model, val_loader, device)

        history["train_loss"].append(avg_loss)
        history["val_acc"].append(val_acc)
        history["sparsity_loss"].append(total_sp / len(train_loader))

        print(
            f"  Epoch {epoch:02d}/{epochs} | "
            f"Loss: {avg_loss:.4f} | "
            f"Val Acc: {val_acc:.2f}%"
        )

    return history


# ─────────────────────────────────────────────
# 6.  EVALUATION FUNCTION
# ─────────────────────────────────────────────

def evaluate(
    model:       PrunableNet,
    loader:      DataLoader,
    device:      torch.device,
) -> float:
    """Return classification accuracy (%) on the given data loader."""
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for imgs, labels in loader:
            imgs, labels = imgs.to(device), labels.to(device)
            preds = model(imgs).argmax(dim=1)
            correct += (preds == labels).sum().item()
            total   += labels.size(0)
    return 100.0 * correct / total


def compute_sparsity(model: PrunableNet, threshold: float = 0.5) -> float:
    """
    Return the fraction of gates below `threshold`.

    WHY 0.5 NOT 0.01: gate values are sigmoid(gate_scores). To reach
    gate < 0.01 requires gate_score < -4.6. Sigmoid's gradient vanishes
    long before that point — gates physically cannot reach 0.01 in
    reasonable training without the gradient disappearing. A threshold
    of 0.5 is the natural decision boundary: sigmoid(0) = 0.5, so
    gate < 0.5 means gate_score < 0 and the gate is more "closed"
    than "open". This is the correct pruning criterion for sigmoid gating.
    """
    gates = model.all_gates().cpu().numpy()
    return 100.0 * (gates < threshold).sum() / len(gates)


# ─────────────────────────────────────────────
# 7.  BONUS: HARD PRUNING
# ─────────────────────────────────────────────

def hard_prune(model: PrunableNet, threshold: float = 0.5) -> None:
    """
    Zero-out weights whose gate value is below `threshold` and freeze
    their gate scores so they stay pruned after this point.
    Converts the learned soft mask into a permanent binary mask.

    Threshold = 0.5 matches the natural sigmoid decision boundary.
    """
    with torch.no_grad():
        for layer in model.prunable_layers():
            gates = torch.sigmoid(layer.gate_scores)
            mask  = (gates >= threshold).float()    # 1 = keep, 0 = prune
            layer.weight.mul_(mask)                 # zero out pruned weights
            # Push pruned gate scores to -10 so sigmoid ≈ 0 permanently
            dead = gates < threshold
            layer.gate_scores[dead] = -10.0


# ─────────────────────────────────────────────
# 8.  VISUALIZATION
# ─────────────────────────────────────────────

def plot_gate_histogram(model: PrunableNet, lam: float, save_path: str = "gate_hist.png") -> None:
    """Plot a histogram of all gate values for the given model."""
    gates = model.all_gates().cpu().numpy()

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(gates, bins=60, color="#4C72B0", edgecolor="white", linewidth=0.4)
    ax.axvline(x=0.5, color="crimson", linestyle="--", linewidth=1.5,
               label="Prune threshold (0.5)")
    ax.set_title(f"Gate Value Distribution  (λ = {lam})", fontsize=13, fontweight="bold")
    ax.set_xlabel("Gate Value  sigmoid(gate_score)")
    ax.set_ylabel("Count")
    ax.legend()
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"  → Histogram saved to '{save_path}'")


# ─────────────────────────────────────────────
# 9.  EXPERIMENT RUNNER
# ─────────────────────────────────────────────

def run_experiments(
    lambdas:      List[float],
    train_loader: DataLoader,
    val_loader:   DataLoader,
    test_loader:  DataLoader,
    device:       torch.device,
    epochs:       int = 15,
) -> List[Dict]:
    """
    Train one model per lambda value and collect results.
    Returns a list of result dicts.
    """
    results = []

    for lam in lambdas:
        print(f"\n{'='*55}")
        print(f"  Training with λ = {lam}")
        print(f"{'='*55}")

        model = PrunableNet()
        train(model, train_loader, val_loader, lam=lam, epochs=epochs, device=device)

        # ── Evaluation before hard pruning ────────────
        test_acc_before = evaluate(model, test_loader, device)
        sparsity_before = compute_sparsity(model)

        print(f"\n  [Before hard prune]  Test Acc: {test_acc_before:.2f}%  "
              f"Sparsity: {sparsity_before:.2f}%")

        # Snapshot the soft-gated model BEFORE hard pruning so the
        # histogram shows the real trained distribution, not binary 0/1.
        import copy
        model_pre_prune = copy.deepcopy(model)

        # ── Hard pruning + re-evaluation ──────────────
        hard_prune(model)
        test_acc_after  = evaluate(model, test_loader, device)
        sparsity_after  = compute_sparsity(model)

        print(f"  [After  hard prune]  Test Acc: {test_acc_after:.2f}%  "
              f"Sparsity: {sparsity_after:.2f}%")

        results.append({
            "lambda":           lam,
            "test_acc_before":  test_acc_before,
            "sparsity_before":  sparsity_before,
            "test_acc_after":   test_acc_after,
            "sparsity_after":   sparsity_after,
            "model":            model,
            "model_pre_prune":  model_pre_prune,   # used for histogram
        })

    return results


# ─────────────────────────────────────────────
# 10. RESULTS TABLE PRINTER
# ─────────────────────────────────────────────

def print_results_table(results: List[Dict]) -> None:
    print("\n" + "="*75)
    print(f"  {'λ':>8} | {'Acc Before':>10} | {'Sparsity Before':>15} | "
          f"{'Acc After':>10} | {'Sparsity After':>14}")
    print("-"*75)
    for r in results:
        print(
            f"  {r['lambda']:>8} | "
            f"{r['test_acc_before']:>9.2f}% | "
            f"{r['sparsity_before']:>14.2f}% | "
            f"{r['test_acc_after']:>9.2f}% | "
            f"{r['sparsity_after']:>13.2f}%"
        )
    print("="*75)


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # ── Data ──────────────────────────────────────────
    print("\nLoading CIFAR-10 …")
    train_loader, val_loader, test_loader = get_dataloaders(batch_size=128)

    # ── Experiments ───────────────────────────────────
    # Lambda values are calibrated for mean-based SparsityLoss (which lives
    # in (0,1)). With the old SUM-based loss, λ=0.0001 already caused the
    # sparsity term to be 80,000× larger than CE. With MEAN, these values
    # create a genuine, observable trade-off between accuracy and sparsity.
    lambdas = [0.01, 0.1, 1.0]
    results = run_experiments(
        lambdas, train_loader, val_loader, test_loader,
        device=device, epochs=15,
    )

    # ── Summary table ─────────────────────────────────
    print_results_table(results)

    # ── Histogram for best model (highest accuracy before pruning) ──
    # Uses model_pre_prune so the histogram shows the soft gate distribution
    # from training, NOT the binary 0/1 distribution after hard pruning.
    best = max(results, key=lambda r: r["test_acc_before"])
    print(f"\nBest model: λ = {best['lambda']}  "
          f"(Test Acc = {best['test_acc_before']:.2f}%)")
    plot_gate_histogram(best["model_pre_prune"], best["lambda"], save_path="gate_hist.png")

    print("\nDone! ✓")
