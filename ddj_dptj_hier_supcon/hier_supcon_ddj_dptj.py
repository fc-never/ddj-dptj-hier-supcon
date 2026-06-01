from __future__ import annotations

import argparse
import csv
import json
import os
import random
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms


SEED = 20260601
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

THIS_DIR = Path(__file__).resolve().parent
DEFAULT_DATASET_ROOT = THIS_DIR.parents[1] / "matlab" / "Dataset_DDJ_DPTJ_PureMix_Matched"
DEFAULT_OUT_DIR = THIS_DIR / "results"

CLASS_NAMES = ["DDJ_Pure", "DDJ_Mix", "DPTJ_Pure", "DPTJ_Mix"]
FEATURE_COLS = [f"feat{i}" for i in range(1, 11)]
META_COLS = ["pair_id", "JSR_dB", "SNR_dB", "range_m"]


@dataclass
class EvalResult:
    labels: np.ndarray
    class_pred: np.ndarray
    hier_pred: np.ndarray
    class_probs: np.ndarray
    jammer_pred: np.ndarray
    presence_pred: np.ndarray


def seed_everything(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def label_to_jammer_presence(labels: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    labels = labels.long()
    jammer = torch.div(labels, 2, rounding_mode="floor")
    presence = labels.remainder(2)
    return jammer, presence


def class_from_jammer_presence(jammer: torch.Tensor, presence: torch.Tensor) -> torch.Tensor:
    return jammer.long() * 2 + presence.long()


def make_grad_scaler(enabled: bool):
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        return torch.amp.GradScaler("cuda", enabled=enabled)
    return torch.cuda.amp.GradScaler(enabled=enabled)


def autocast_context(enabled: bool):
    if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
        return torch.amp.autocast("cuda", enabled=enabled)
    return torch.cuda.amp.autocast(enabled=enabled)


def load_weights(path: Path) -> dict[str, torch.Tensor]:
    try:
        return torch.load(path, map_location=DEVICE, weights_only=True)
    except TypeError:
        return torch.load(path, map_location=DEVICE)


def stratified_limit(df: pd.DataFrame, max_samples: int | None, seed: int = SEED) -> pd.DataFrame:
    if max_samples is None or max_samples >= len(df):
        return df.copy()
    labels = sorted(df["label"].unique().tolist())
    per_class = max(1, max_samples // max(1, len(labels)))
    rng = np.random.default_rng(seed)
    parts = []
    for label in labels:
        sub = df[df["label"] == label]
        take = min(per_class, len(sub))
        parts.append(sub.sample(n=take, random_state=int(rng.integers(0, 1_000_000))))
    out = pd.concat(parts, axis=0)
    if len(out) < max_samples:
        rest = df.drop(out.index, errors="ignore")
        if len(rest) > 0:
            add = rest.sample(
                n=min(max_samples - len(out), len(rest)),
                random_state=int(rng.integers(0, 1_000_000)),
            )
            out = pd.concat([out, add], axis=0)
    return out.sample(frac=1.0, random_state=seed).reset_index(drop=True)


class ImageOnlyDataset(Dataset):
    def __init__(self, csv_file: Path, dataset_root: Path, image_size: int, max_samples: int | None = None) -> None:
        df = pd.read_csv(csv_file)
        self.df = stratified_limit(df, max_samples)
        self.dataset_root = dataset_root
        self.transform = transforms.Compose([transforms.Resize((image_size, image_size)), transforms.ToTensor()])

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> torch.Tensor:
        rel = str(self.df.loc[idx, "path"]).replace("\\", os.sep).replace("/", os.sep)
        image = Image.open(self.dataset_root / rel).convert("L")
        return self.transform(image)


class MatchedPureMixDataset(Dataset):
    def __init__(
        self,
        csv_file: Path,
        dataset_root: Path,
        image_size: int,
        image_mean: float,
        image_std: float,
        feature_mean: np.ndarray,
        feature_std: np.ndarray,
        max_samples: int | None = None,
        is_train: bool = False,
    ) -> None:
        df = pd.read_csv(csv_file)
        missing = [c for c in FEATURE_COLS if c not in df.columns]
        if missing:
            raise ValueError(f"{csv_file} is missing feature columns: {missing}")
        self.df = stratified_limit(df[df["label"].isin(range(4))].copy(), max_samples)
        self.dataset_root = dataset_root
        self.feature_mean = feature_mean.astype(np.float64)
        self.feature_std = feature_std.astype(np.float64)
        ops: list[object] = [transforms.Resize((image_size, image_size))]
        if is_train:
            ops.append(transforms.RandomAffine(degrees=0, translate=(0.02, 0.02), scale=(0.98, 1.02)))
        ops.extend([transforms.ToTensor(), transforms.Normalize(mean=[image_mean], std=[image_std])])
        self.transform = transforms.Compose(ops)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        rel = str(row["path"]).replace("\\", os.sep).replace("/", os.sep)
        image = Image.open(self.dataset_root / rel).convert("L")
        image = self.transform(image)

        raw = row[FEATURE_COLS].to_numpy(dtype=np.float64)
        norm = (raw - self.feature_mean) / self.feature_std
        label = int(row["label"])
        jammer = label // 2
        presence = label % 2
        return (
            image,
            torch.tensor(norm, dtype=torch.float32),
            torch.tensor(label, dtype=torch.long),
            torch.tensor(jammer, dtype=torch.long),
            torch.tensor(presence, dtype=torch.long),
        )


def compute_image_mean_std(csv_file: Path, dataset_root: Path, image_size: int, max_samples: int = 1200) -> tuple[float, float]:
    dataset = ImageOnlyDataset(csv_file, dataset_root, image_size=image_size, max_samples=max_samples)
    loader = DataLoader(dataset, batch_size=64, shuffle=False, num_workers=0)
    total = 0
    sum_x = 0.0
    sum_x2 = 0.0
    for images in loader:
        images = images.float()
        total += images.numel()
        sum_x += float(images.sum())
        sum_x2 += float((images * images).sum())
    mean = sum_x / max(1, total)
    var = max(1e-12, sum_x2 / max(1, total) - mean * mean)
    return float(mean), float(np.sqrt(var))


def compute_feature_stats(csv_file: Path) -> tuple[np.ndarray, np.ndarray]:
    df = pd.read_csv(csv_file)
    feats = df[FEATURE_COLS].to_numpy(dtype=np.float64)
    mean = feats.mean(axis=0)
    std = feats.std(axis=0)
    std[std < 1e-8] = 1.0
    return mean, std


class HierSupConNet(nn.Module):
    def __init__(
        self,
        num_classes: int = 4,
        feature_dim: int = 10,
        projection_dim: int = 128,
        pretrained: bool = False,
    ) -> None:
        super().__init__()
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        resnet = models.resnet18(weights=weights)
        old_conv = resnet.conv1
        resnet.conv1 = nn.Conv2d(
            in_channels=1,
            out_channels=old_conv.out_channels,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=False,
        )
        if pretrained:
            with torch.no_grad():
                resnet.conv1.weight.copy_(old_conv.weight.mean(dim=1, keepdim=True)[:, :, 2:5, 2:5])
        resnet.maxpool = nn.Conv2d(64, 64, kernel_size=3, stride=2, padding=1, bias=False)
        self.image_backbone = nn.Sequential(*list(resnet.children())[:-1])

        self.feature_mlp = nn.Sequential(
            nn.Linear(feature_dim, 64),
            nn.ReLU(inplace=True),
            nn.LayerNorm(64),
            nn.Linear(64, 128),
            nn.ReLU(inplace=True),
            nn.LayerNorm(128),
        )

        fused_dim = resnet.fc.in_features + 128
        self.fusion = nn.Sequential(
            nn.Linear(fused_dim, 256),
            nn.ReLU(inplace=True),
            nn.BatchNorm1d(256),
            nn.Dropout(0.2),
        )
        self.class_head = nn.Linear(256, num_classes)
        self.jammer_head = nn.Linear(256, 2)
        self.presence_head = nn.Linear(256, 2)
        self.projection_head = nn.Sequential(
            nn.Linear(256, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, projection_dim),
        )

    def forward(self, images: torch.Tensor, features: torch.Tensor) -> dict[str, torch.Tensor]:
        image_features = self.image_backbone(images).flatten(1)
        feature_hidden = self.feature_mlp(features)
        fused = torch.cat([image_features, feature_hidden], dim=1)
        embedding = self.fusion(fused)
        projection = F.normalize(self.projection_head(embedding), dim=1)
        return {
            "embedding": embedding,
            "projection": projection,
            "class_logits": self.class_head(embedding),
            "jammer_logits": self.jammer_head(embedding),
            "presence_logits": self.presence_head(embedding),
        }


def supervised_contrastive_loss(features: torch.Tensor, labels: torch.Tensor, temperature: float = 0.2) -> torch.Tensor:
    if features.size(0) <= 1:
        return features.sum() * 0.0
    features = F.normalize(features, dim=1)
    labels = labels.view(-1, 1)
    mask = torch.eq(labels, labels.T).float().to(features.device)
    logits = torch.matmul(features, features.T) / temperature
    logits = logits - logits.max(dim=1, keepdim=True).values.detach()

    logits_mask = torch.ones_like(mask) - torch.eye(mask.size(0), device=features.device)
    mask = mask * logits_mask
    exp_logits = torch.exp(logits) * logits_mask
    log_prob = logits - torch.log(exp_logits.sum(dim=1, keepdim=True) + 1e-12)

    positive_count = mask.sum(dim=1)
    valid = positive_count > 0
    if not torch.any(valid):
        return features.sum() * 0.0
    mean_log_prob_pos = (mask * log_prob).sum(dim=1)[valid] / positive_count[valid]
    return -mean_log_prob_pos.mean()


def train_one_epoch(
    model: HierSupConNet,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scaler: torch.cuda.amp.GradScaler,
    args: argparse.Namespace,
) -> dict[str, float]:
    model.train()
    totals = {"loss": 0.0, "class": 0.0, "jammer": 0.0, "presence": 0.0, "supcon": 0.0}
    n_seen = 0
    use_amp = bool(args.amp and DEVICE.type == "cuda")
    for images, feats, labels, jammer, presence in loader:
        images = images.to(DEVICE)
        feats = feats.to(DEVICE)
        labels = labels.to(DEVICE)
        jammer = jammer.to(DEVICE)
        presence = presence.to(DEVICE)

        optimizer.zero_grad(set_to_none=True)
        with autocast_context(enabled=use_amp):
            out = model(images, feats)
            class_loss = F.cross_entropy(out["class_logits"], labels, label_smoothing=args.label_smoothing)
            jammer_loss = F.cross_entropy(out["jammer_logits"], jammer, label_smoothing=args.label_smoothing)
            presence_loss = F.cross_entropy(out["presence_logits"], presence, label_smoothing=args.label_smoothing)
            supcon_loss = supervised_contrastive_loss(out["projection"], labels, temperature=args.temperature)
            loss = (
                args.class_weight * class_loss
                + args.jammer_weight * jammer_loss
                + args.presence_weight * presence_loss
                + args.supcon_weight * supcon_loss
            )
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        scaler.step(optimizer)
        scaler.update()

        bs = labels.numel()
        n_seen += bs
        totals["loss"] += float(loss.detach()) * bs
        totals["class"] += float(class_loss.detach()) * bs
        totals["jammer"] += float(jammer_loss.detach()) * bs
        totals["presence"] += float(presence_loss.detach()) * bs
        totals["supcon"] += float(supcon_loss.detach()) * bs
    return {key: val / max(1, n_seen) for key, val in totals.items()}


@torch.no_grad()
def evaluate(model: HierSupConNet, loader: DataLoader) -> EvalResult:
    model.eval()
    labels_all, class_pred_all, hier_pred_all = [], [], []
    class_probs_all, jammer_pred_all, presence_pred_all = [], [], []
    for images, feats, labels, _jammer, _presence in loader:
        images = images.to(DEVICE)
        feats = feats.to(DEVICE)
        out = model(images, feats)
        class_probs = F.softmax(out["class_logits"], dim=1)
        class_pred = class_probs.argmax(dim=1).cpu()
        jammer_pred = out["jammer_logits"].argmax(dim=1).cpu()
        presence_pred = out["presence_logits"].argmax(dim=1).cpu()
        hier_pred = class_from_jammer_presence(jammer_pred, presence_pred)

        labels_all.append(labels.numpy())
        class_pred_all.append(class_pred.numpy())
        hier_pred_all.append(hier_pred.numpy())
        class_probs_all.append(class_probs.cpu().numpy())
        jammer_pred_all.append(jammer_pred.numpy())
        presence_pred_all.append(presence_pred.numpy())
    return EvalResult(
        labels=np.concatenate(labels_all),
        class_pred=np.concatenate(class_pred_all),
        hier_pred=np.concatenate(hier_pred_all),
        class_probs=np.concatenate(class_probs_all),
        jammer_pred=np.concatenate(jammer_pred_all),
        presence_pred=np.concatenate(presence_pred_all),
    )


def confusion_matrix(labels: np.ndarray, preds: np.ndarray, num_classes: int = 4) -> np.ndarray:
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for y, p in zip(labels, preds):
        cm[int(y), int(p)] += 1
    return cm


def accuracy(cm: np.ndarray) -> float:
    return float(np.trace(cm) / max(1, cm.sum()))


def pair_cross_confusion(cm: np.ndarray, pair: tuple[int, int]) -> float:
    a, b = pair
    denom = cm[a].sum() + cm[b].sum()
    return float((cm[a, b] + cm[b, a]) / max(1, denom))


def save_confusion_plot(cm: np.ndarray, title: str, out_path: Path) -> None:
    row_sum = cm.sum(axis=1, keepdims=True)
    row_sum[row_sum == 0] = 1
    rate = cm / row_sum
    fig, ax = plt.subplots(figsize=(6.4, 5.4))
    im = ax.imshow(rate, cmap="Blues", vmin=0, vmax=1)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_xticks(range(len(CLASS_NAMES)))
    ax.set_yticks(range(len(CLASS_NAMES)))
    ax.set_xticklabels(CLASS_NAMES, rotation=35, ha="right")
    ax.set_yticklabels(CLASS_NAMES)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, f"{rate[i, j]:.2f}\n{cm[i, j]}", ha="center", va="center", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def save_learning_curve(history: list[dict[str, float]], out_path: Path) -> None:
    if not history:
        return
    df = pd.DataFrame(history)
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))
    axes[0].plot(df["epoch"], df["train_loss"], marker="o", label="train")
    axes[0].set_title("Training Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].grid(alpha=0.25)
    axes[1].plot(df["epoch"], df["class_acc"], marker="o", label="class head")
    axes[1].plot(df["epoch"], df["hier_acc"], marker="s", label="hier combined")
    axes[1].set_title("Test Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].grid(alpha=0.25)
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def save_summary(out_path: Path, class_cm: np.ndarray, hier_cm: np.ndarray, args: argparse.Namespace, best: dict) -> None:
    rows = []
    for name, cm in [("ClassHead", class_cm), ("HierCombined", hier_cm)]:
        rows.append(
            {
                "Method": name,
                "Accuracy": accuracy(cm),
                "DDJ_Pure_Mix_Cross": pair_cross_confusion(cm, (0, 1)),
                "DPTJ_Pure_Mix_Cross": pair_cross_confusion(cm, (2, 3)),
                "TotalSamples": int(cm.sum()),
            }
        )
    with open(out_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
        f.write("\n# config\n")
        f.write(json.dumps(vars(args), ensure_ascii=False, indent=2, default=str))
        f.write("\n# best\n")
        f.write(json.dumps(best, ensure_ascii=False, indent=2, default=str))


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Hierarchical SupCon DDJ/DPTJ Pure-Mix experiment")
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET_ROOT)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--max-train", type=int, default=None)
    parser.add_argument("--max-test", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--pretrained", action="store_true")
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--reuse-model", action="store_true")
    parser.add_argument("--model-path", type=Path, default=None)
    parser.add_argument("--label-smoothing", type=float, default=0.03)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--class-weight", type=float, default=1.0)
    parser.add_argument("--jammer-weight", type=float, default=0.35)
    parser.add_argument("--presence-weight", type=float, default=0.65)
    parser.add_argument("--supcon-weight", type=float, default=0.15)
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    seed_everything()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.model_path is None:
        args.model_path = args.out_dir / "hier_supcon_best.pth"

    train_csv = args.dataset_root / "train" / "labels.csv"
    test_csv = args.dataset_root / "test" / "labels.csv"
    if not train_csv.exists() or not test_csv.exists():
        raise FileNotFoundError(f"Missing labels.csv under {args.dataset_root}")

    print(f"Device: {DEVICE}")
    print(f"Dataset: {args.dataset_root}")
    print(f"Output: {args.out_dir}")
    print("Computing normalization statistics...")
    image_mean, image_std = compute_image_mean_std(train_csv, args.dataset_root, args.image_size)
    feat_mean, feat_std = compute_feature_stats(train_csv)
    print(f"image mean/std = {image_mean:.6f}/{image_std:.6f}")

    train_ds = MatchedPureMixDataset(
        train_csv,
        args.dataset_root,
        args.image_size,
        image_mean,
        image_std,
        feat_mean,
        feat_std,
        max_samples=args.max_train,
        is_train=True,
    )
    test_ds = MatchedPureMixDataset(
        test_csv,
        args.dataset_root,
        args.image_size,
        image_mean,
        image_std,
        feat_mean,
        feat_std,
        max_samples=args.max_test,
        is_train=False,
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=DEVICE.type == "cuda",
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=DEVICE.type == "cuda",
    )
    print(f"Samples: train={len(train_ds)}, test={len(test_ds)}")

    model = HierSupConNet(num_classes=4, feature_dim=len(FEATURE_COLS), pretrained=args.pretrained).to(DEVICE)
    history: list[dict[str, float]] = []
    best = {"epoch": 0, "score": -1.0, "class_acc": 0.0, "hier_acc": 0.0}
    if args.reuse_model and args.model_path.exists():
        print(f"Loading model: {args.model_path}")
        model.load_state_dict(load_weights(args.model_path))
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs))
        scaler = make_grad_scaler(enabled=bool(args.amp and DEVICE.type == "cuda"))
        for epoch in range(1, args.epochs + 1):
            losses = train_one_epoch(model, train_loader, optimizer, scaler, args)
            scheduler.step()
            eval_result = evaluate(model, test_loader)
            class_cm = confusion_matrix(eval_result.labels, eval_result.class_pred)
            hier_cm = confusion_matrix(eval_result.labels, eval_result.hier_pred)
            class_acc = accuracy(class_cm)
            hier_acc = accuracy(hier_cm)
            score = max(class_acc, hier_acc)
            row = {
                "epoch": epoch,
                "train_loss": losses["loss"],
                "class_loss": losses["class"],
                "jammer_loss": losses["jammer"],
                "presence_loss": losses["presence"],
                "supcon_loss": losses["supcon"],
                "class_acc": class_acc,
                "hier_acc": hier_acc,
            }
            history.append(row)
            if score > best["score"]:
                best = {"epoch": epoch, "score": score, "class_acc": class_acc, "hier_acc": hier_acc}
                torch.save(model.state_dict(), args.model_path)
            print(
                f"Epoch {epoch:03d}/{args.epochs:03d} "
                f"loss={losses['loss']:.4f} class_acc={class_acc:.4f} hier_acc={hier_acc:.4f}"
            )
        pd.DataFrame(history).to_csv(args.out_dir / "learning_curve.csv", index=False, encoding="utf-8-sig")
        model.load_state_dict(load_weights(args.model_path))

    eval_result = evaluate(model, test_loader)
    class_cm = confusion_matrix(eval_result.labels, eval_result.class_pred)
    hier_cm = confusion_matrix(eval_result.labels, eval_result.hier_pred)
    save_confusion_plot(class_cm, "HierSupCon Class Head Confusion", args.out_dir / "class_head_confusion.png")
    save_confusion_plot(hier_cm, "HierSupCon Hier Combined Confusion", args.out_dir / "hier_combined_confusion.png")
    save_learning_curve(history, args.out_dir / "learning_curve.png")
    save_summary(args.out_dir / "hier_supcon_summary.csv", class_cm, hier_cm, args, best)

    print("\n=== Summary ===")
    print(f"ClassHead acc:       {accuracy(class_cm):.4f}")
    print(f"HierCombined acc:    {accuracy(hier_cm):.4f}")
    print(f"ClassHead DDJ cross: {pair_cross_confusion(class_cm, (0, 1)):.4f}")
    print(f"ClassHead DPTJ cross:{pair_cross_confusion(class_cm, (2, 3)):.4f}")
    print(f"Hier DDJ cross:      {pair_cross_confusion(hier_cm, (0, 1)):.4f}")
    print(f"Hier DPTJ cross:     {pair_cross_confusion(hier_cm, (2, 3)):.4f}")
    print(f"Outputs saved to: {args.out_dir}")


if __name__ == "__main__":
    main()
