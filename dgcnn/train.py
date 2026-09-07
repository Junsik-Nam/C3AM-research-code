"""
Training script for the four-layer DGCNN used in the C3AM
machining-feature recognition experiments.

The default configuration matches the four-layer DGCNN setting
reported in Table 4 of the manuscript.

Expected processed dataset files:
    train_data.pt
    val_data.pt
    test_data.pt

Example:
    python train.py \
        --data_dir ../data/processed \
        --output_dir ../outputs
"""

import argparse
import gc
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.amp import GradScaler, autocast
from torch.optim import AdamW
from torch.optim.lr_scheduler import (
    CosineAnnealingWarmRestarts,
    LinearLR,
    SequentialLR,
)
from torch.utils.data import WeightedRandomSampler
from torch_geometric.loader import DataLoader

from evaluate import evaluate, plot_confusion_matrix, save_metrics_json
from metrics import (
    build_confusion,
    class_balanced_weights,
    compute_all_metrics,
    soft_iou_loss,
)
from model import DGCNNBaseline


class EMA:
    """Maintain an exponential moving average of model parameters."""

    def __init__(self, model, decay=0.9995):
        self.decay = decay
        self.model = model
        self.shadow = [
            parameter.detach().clone()
            for parameter in model.parameters()
        ]

    @torch.no_grad()
    def update(self):
        for parameter, shadow in zip(
            self.model.parameters(),
            self.shadow,
        ):
            shadow.mul_(self.decay).add_(
                parameter.detach(),
                alpha=1.0 - self.decay,
            )

    @torch.no_grad()
    def swap_to_shadow(self):
        for parameter, shadow in zip(
            self.model.parameters(),
            self.shadow,
        ):
            parameter.data, shadow.data = (
                shadow.data.clone(),
                parameter.data.clone(),
            )


def load_datasets(data_dir):
    """Load processed train, validation, and test graph datasets."""
    train_path = os.path.join(data_dir, "train_data.pt")
    val_path = os.path.join(data_dir, "val_data.pt")
    test_path = os.path.join(data_dir, "test_data.pt")

    required_paths = [train_path, val_path, test_path]

    if not all(os.path.exists(path) for path in required_paths):
        raise FileNotFoundError(
            f"Processed dataset files were not found in: {data_dir}"
        )

    train_data = torch.load(train_path, weights_only=False)
    val_data = torch.load(val_path, weights_only=False)
    test_data = torch.load(test_path, weights_only=False)

    print("=" * 70)
    print("Dataset loaded")
    print("=" * 70)
    print(f"Train graphs:      {len(train_data):,}")
    print(f"Validation graphs: {len(val_data):,}")
    print(f"Test graphs:       {len(test_data):,}")
    print("=" * 70)

    return train_data, val_data, test_data


def load_class_names(mapping_path, num_classes):
    """Load display names from class_mapping.json when available."""
    if mapping_path is None:
        return [f"Class_{i}" for i in range(num_classes)]

    import json

    with open(mapping_path, "r", encoding="utf-8") as file:
        mapping = json.load(file)

    return [
        mapping.get(str(index), f"Class_{index}")
        for index in range(num_classes)
    ]


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Train and evaluate the four-layer DGCNN "
            "used in the C3AM study."
        )
    )

    parser.add_argument(
        "--data_dir",
        default="../data/processed",
        help=(
            "Directory containing train_data.pt, "
            "val_data.pt, and test_data.pt."
        ),
    )
    parser.add_argument(
        "--output_dir",
        default="../outputs",
        help="Directory for checkpoints and evaluation outputs.",
    )
    parser.add_argument(
        "--class_mapping",
        default="../data/class_mapping.json",
        help="Path to class_mapping.json.",
    )

    parser.add_argument("--input_dim", type=int, default=179)
    parser.add_argument("--hidden_dim", type=int, default=384)
    parser.add_argument("--num_classes", type=int, default=25)

    parser.add_argument("--k1", type=int, default=12)
    parser.add_argument("--k2", type=int, default=24)
    parser.add_argument("--k3", type=int, default=36)
    parser.add_argument("--k4", type=int, default=48)

    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--learning_rate", type=float, default=3e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=25)

    return parser.parse_args()


def main():
    args = parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    train_data, val_data, test_data = load_datasets(args.data_dir)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    print(f"Device: {device}")

    model = DGCNNBaseline(
        input_dim=args.input_dim,
        hidden_dim=args.hidden_dim,
        output_dim=args.num_classes,
        k1=args.k1,
        k2=args.k2,
        k3=args.k3,
        k4=args.k4,
    ).to(device)

    total_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
    )
    print(f"Total parameters: {total_parameters:,}")

    all_train_labels = torch.cat(
        [graph.y for graph in train_data]
    ).cpu()

    class_weights = class_balanced_weights(
        all_train_labels,
        args.num_classes,
        beta=0.999,
    ).to(device)

    graph_weights = []

    for graph in train_data:
        labels = graph.y.detach().cpu().long()

        if labels.numel() == 0:
            graph_weights.append(1.0)
        else:
            mean_weight = (
                class_weights.detach().cpu()[labels].mean().item()
            )
            graph_weights.append(mean_weight)

    graph_weights = torch.tensor(
        graph_weights,
        dtype=torch.double,
    )
    graph_weights = torch.pow(graph_weights, 0.75)

    sampler = WeightedRandomSampler(
        weights=graph_weights,
        num_samples=len(train_data),
        replacement=True,
    )

    train_loader = DataLoader(
        train_data,
        batch_size=args.batch_size,
        sampler=sampler,
        drop_last=True,
        num_workers=4,
        pin_memory=True,
        persistent_workers=False,
    )

    val_loader = DataLoader(
        val_data,
        batch_size=args.batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=4,
        pin_memory=True,
        persistent_workers=False,
    )

    test_loader = DataLoader(
        test_data,
        batch_size=args.batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=4,
        pin_memory=True,
        persistent_workers=False,
    )

    optimizer = AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )

    warmup_epochs = max(1, int(args.epochs * 0.1))

    cosine_scheduler = CosineAnnealingWarmRestarts(
        optimizer,
        T_0=50,
        T_mult=2,
        eta_min=1e-6,
    )

    scheduler = SequentialLR(
        optimizer,
        schedulers=[
            LinearLR(
                optimizer,
                start_factor=0.2,
                end_factor=1.0,
                total_iters=warmup_epochs,
            ),
            cosine_scheduler,
        ],
        milestones=[warmup_epochs],
    )

    ema = EMA(model, decay=0.9995)

    use_amp = True
    scaler = GradScaler(
        "cuda",
        enabled=(
            use_amp
            and device.type == "cuda"
        ),
    )

    best_val_miou = 0.0
    best_epoch = 0
    patience_counter = 0

    checkpoint_path = (
        output_dir / "dgcnn_4layer_best.pth"
    )

    print("\nStarting training...\n")

    for epoch in range(args.epochs):
        model.train()

        total_train_loss = 0.0
        train_predictions = []
        train_labels = []

        for batch in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad(set_to_none=True)

            with autocast(
                device_type="cuda",
                enabled=(
                    use_amp
                    and device.type == "cuda"
                ),
            ):
                logits = model(batch.x, batch.batch)

                ce_loss = F.cross_entropy(
                    logits,
                    batch.y,
                    weight=class_weights,
                    label_smoothing=0.06,
                )

                iou_loss = soft_iou_loss(
                    logits,
                    batch.y,
                    args.num_classes,
                )

                loss = ce_loss + 0.6 * iou_loss

            scaler.scale(loss).backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=1.0,
            )

            scaler.step(optimizer)
            scaler.update()

            ema.update()

            total_train_loss += loss.item()

            predictions = logits.argmax(dim=1)
            train_predictions.append(
                predictions.detach().cpu()
            )
            train_labels.append(
                batch.y.detach().cpu()
            )

        scheduler.step()
        current_lr = scheduler.get_last_lr()[0]

        ema.swap_to_shadow()

        train_confusion = build_confusion(
            torch.cat(train_predictions),
            torch.cat(train_labels),
            args.num_classes,
        )
        train_metrics = compute_all_metrics(
            train_confusion
        )

        (
            val_loss,
            val_metrics,
            val_confusion,
        ) = evaluate(
            model,
            val_loader,
            device,
            args.num_classes,
            use_amp=use_amp,
        )

        ema.swap_to_shadow()

        average_train_loss = (
            total_train_loss
            / max(1, len(train_loader))
        )

        print(
            f"Epoch {epoch + 1}/{args.epochs} | "
            f"LR={current_lr:.6f} | "
            f"Train loss={average_train_loss:.4f} | "
            f"Train Acc={train_metrics['overall_acc']:.4f} | "
            f"Train mIoU={train_metrics['miou']:.4f} | "
            f"Val loss={val_loss:.4f} | "
            f"Val Acc={val_metrics['overall_acc']:.4f} | "
            f"Val mIoU={val_metrics['miou']:.4f}"
        )

        if val_metrics["miou"] > best_val_miou:
            best_val_miou = val_metrics["miou"]
            best_epoch = epoch + 1
            patience_counter = 0

            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict":
                        model.state_dict(),
                    "ema_shadow":
                        ema.shadow,
                    "val_metrics":
                        val_metrics,
                    "train_metrics":
                        train_metrics,
                    "val_confusion":
                        val_confusion,
                    "train_confusion":
                        train_confusion,
                },
                checkpoint_path,
            )

            print(
                "Best model saved "
                f"(Val mIoU={best_val_miou:.4f})"
            )

        else:
            patience_counter += 1

            if patience_counter >= args.patience:
                print(
                    f"Early stopping at epoch {epoch + 1}"
                )
                break

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        gc.collect()

    print("\n" + "=" * 70)
    print(
        f"Best validation mIoU: "
        f"{best_val_miou:.4f} "
        f"at epoch {best_epoch}"
    )

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False,
    )
    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    (
        test_loss,
        test_metrics,
        test_confusion,
    ) = evaluate(
        model,
        test_loader,
        device,
        args.num_classes,
        use_amp=use_amp,
    )

    print(f"Test loss: {test_loss:.4f}")
    print(
        "Overall accuracy: "
        f"{test_metrics['overall_acc']:.4f}"
    )
    print(
        "Macro F1: "
        f"{test_metrics['f1_macro']:.4f}"
    )
    print(
        "Macro precision: "
        f"{test_metrics['precision_macro']:.4f}"
    )
    print(
        "Macro recall: "
        f"{test_metrics['recall_macro']:.4f}"
    )
    print(
        f"mIoU: {test_metrics['miou']:.4f}"
    )

    report = {
        "experiment":
            "C3AM DGCNN four-layer model",
        "model_architecture":
            "Four-layer DGCNN without attention "
            "or multi-scale fusion",
        "total_parameters":
            int(total_parameters),
        "best_val_epoch":
            int(best_epoch),
        "best_val_metrics":
            checkpoint.get(
                "val_metrics",
                {},
            ),
        "final_test_metrics":
            test_metrics,
    }

    save_metrics_json(
        report,
        output_dir / "dgcnn_4layer_metrics.json",
    )

    np.save(
        output_dir / "dgcnn_4layer_test_confusion.npy",
        test_confusion,
    )

    class_names = load_class_names(
        args.class_mapping,
        args.num_classes,
    )

    plot_confusion_matrix(
        test_confusion,
        class_names=class_names,
        save_path=(
            output_dir
            / "dgcnn_4layer_confusion_matrix.png"
        ),
    )

    print("=" * 70)
    print("Evaluation outputs saved to:")
    print(
        f"  {output_dir / 'dgcnn_4layer_metrics.json'}"
    )
    print(
        f"  {output_dir / 'dgcnn_4layer_test_confusion.npy'}"
    )
    print(
        f"  {output_dir / 'dgcnn_4layer_confusion_matrix.png'}"
    )
    print("=" * 70)


if __name__ == "__main__":
    main()
