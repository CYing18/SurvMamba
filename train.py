"""Train SurvMamba with patient-level cross-validation."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch
from sklearn.model_selection import KFold
from torch.utils.data import DataLoader

from survmamba import DiscreteTimeNLLLoss, SurvMamba
from survmamba.data import PathwayFeatureBuilder, SlideSurvivalDataset, read_slide_manifest, single_patient_collate
from survmamba.training import run_epoch, set_seed


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train SurvMamba with WSI patch features and RNA expression.")
    parser.add_argument("--slide-manifest", required=True, help="CSV mapping each slide to its patch-feature filename.")
    parser.add_argument("--status-csv", required=True, help="CSV containing label, OS_time, and status columns.")
    parser.add_argument("--rnaseq-csv", required=True, help="RNA-expression CSV indexed by patient ID.")
    parser.add_argument("--feature-dir", required=True, help="Directory containing per-slide patch-feature CSV files.")
    parser.add_argument("--pathway-file", required=True, help="Tab-separated pathway mapping file supplied by the user.")
    parser.add_argument("--output-dir", required=True, help="Directory for checkpoints and metrics.")
    parser.add_argument("--slide-column", default=None, help="Manifest column containing the patch-feature filename.")
    parser.add_argument("--patient-id-column", default=None, help="Optional manifest column containing patient IDs.")
    parser.add_argument("--image-path-column", default="img_path", help="Patch-feature column containing patch paths.")
    parser.add_argument("--feature-dim", type=int, default=768, help="Dimension of each patch feature vector.")
    parser.add_argument("--num-time-bins", type=int, default=4, help="Number of discrete survival-time bins.")
    parser.add_argument("--embed-dim", type=int, default=512, help="Latent feature dimension.")
    parser.add_argument("--depth", type=int, default=1, help="Number of Mamba blocks per encoder.")
    parser.add_argument("--drop-path-rate", type=float, default=0.1, help="Stochastic-depth rate.")
    parser.add_argument("--epochs", type=int, default=30, help="Training epochs per fold.")
    parser.add_argument("--folds", type=int, default=5, help="Number of patient-level cross-validation folds.")
    parser.add_argument("--fold", type=int, default=None, help="Optional zero-based fold index to run.")
    parser.add_argument("--learning-rate", type=float, default=2e-4, help="RAdam learning rate.")
    parser.add_argument("--weight-decay", type=float, default=5e-3, help="Optimizer weight decay.")
    parser.add_argument("--num-workers", type=int, default=4, help="Data-loader worker count.")
    parser.add_argument("--seed", type=int, default=0, help="Random seed.")
    parser.add_argument("--device", default="cuda", help="Torch device. The bundled Mamba dependency requires CUDA.")
    return parser.parse_args()


def make_loader(dataset: SlideSurvivalDataset, shuffle: bool, num_workers: int, device: torch.device) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=1,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
        persistent_workers=num_workers > 0,
        collate_fn=single_patient_collate,
    )


def save_checkpoint(path: Path, model: SurvMamba, optimizer: torch.optim.Optimizer, metadata: dict) -> None:
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "metadata": metadata,
        },
        path,
    )


def main() -> None:
    args = parse_arguments()
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA is required by the bundled custom Mamba implementation, but no CUDA device is available.")
    if args.depth < 1 or args.folds < 2 or args.epochs < 1:
        raise ValueError("depth, folds, and epochs must be positive; folds must be at least two.")
    if args.fold is not None and not 0 <= args.fold < args.folds:
        raise ValueError("fold must be between 0 and folds - 1.")

    device = torch.device(args.device)
    set_seed(args.seed)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    manifest = read_slide_manifest(args.slide_manifest, args.slide_column, args.patient_id_column)
    pathway_builder = PathwayFeatureBuilder.from_files(args.rnaseq_csv, args.pathway_file)
    patient_ids = manifest["patient_id"].drop_duplicates().to_numpy()
    if len(patient_ids) < args.folds:
        raise ValueError("The manifest has fewer unique patients than requested folds.")

    run_configuration = vars(args) | {"pathway_sizes": pathway_builder.pathway_sizes}
    (output_dir / "config.json").write_text(json.dumps(run_configuration, indent=2), encoding="utf-8")
    splitter = KFold(n_splits=args.folds, shuffle=True, random_state=args.seed)

    for fold_index, (train_indices, validation_indices) in enumerate(splitter.split(patient_ids)):
        if args.fold is not None and fold_index != args.fold:
            continue
        fold_dir = output_dir / f"fold_{fold_index}"
        fold_dir.mkdir(exist_ok=True)

        train_patients = set(patient_ids[train_indices])
        validation_patients = set(patient_ids[validation_indices])
        train_manifest = manifest[manifest["patient_id"].isin(train_patients)]
        validation_manifest = manifest[manifest["patient_id"].isin(validation_patients)]
        train_dataset = SlideSurvivalDataset(
            train_manifest,
            args.feature_dir,
            args.status_csv,
            pathway_builder,
            args.feature_dim,
            args.image_path_column,
        )
        validation_dataset = SlideSurvivalDataset(
            validation_manifest,
            args.feature_dir,
            args.status_csv,
            pathway_builder,
            args.feature_dim,
            args.image_path_column,
        )
        train_loader = make_loader(train_dataset, shuffle=True, num_workers=args.num_workers, device=device)
        validation_loader = make_loader(validation_dataset, shuffle=False, num_workers=args.num_workers, device=device)

        model = SurvMamba(
            input_size=args.feature_dim,
            num_classes=args.num_time_bins,
            num_pathway_in_function=pathway_builder.pathway_sizes,
            embed_dim=args.embed_dim,
            depth=args.depth,
            drop_path_rate=args.drop_path_rate,
        ).to(device)
        loss_function = DiscreteTimeNLLLoss()
        optimizer = torch.optim.RAdam(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)

        best_score = -math.inf
        metrics_path = fold_dir / "metrics.jsonl"
        for epoch in range(1, args.epochs + 1):
            train_metrics = run_epoch(model, train_loader, loss_function, device, optimizer)
            validation_metrics = run_epoch(model, validation_loader, loss_function, device)
            metrics = {
                "epoch": epoch,
                "train_loss": train_metrics.loss,
                "train_c_index": train_metrics.c_index,
                "validation_loss": validation_metrics.loss,
                "validation_c_index": validation_metrics.c_index,
            }
            with metrics_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(metrics) + "\n")

            metadata = {"epoch": epoch, "model_config": run_configuration}
            save_checkpoint(fold_dir / "last.pt", model, optimizer, metadata)
            score = validation_metrics.c_index
            if math.isnan(score):
                score = -validation_metrics.loss
            if score >= best_score:
                best_score = score
                save_checkpoint(fold_dir / "best.pt", model, optimizer, metadata)
            print(json.dumps({"fold": fold_index, **metrics}))


if __name__ == "__main__":
    main()
