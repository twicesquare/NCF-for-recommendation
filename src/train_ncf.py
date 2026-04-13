import os
import json
import random
import argparse
from datetime import datetime

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.dataset import (
    NCFTrainDataset,
    load_processed_data,
    get_num_users_items,
    build_eval_candidates,
)
from src.model_ncf import NeuMF


# =========================
# 1. Reproducibility
# =========================
def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# =========================
# 2. Metrics
# =========================
def hit_rate_at_k(ranklist, gt_item, k=10):
    return 1.0 if gt_item in ranklist[:k] else 0.0


def ndcg_at_k(ranklist, gt_item, k=10):
    if gt_item in ranklist[:k]:
        idx = ranklist[:k].index(gt_item)
        return 1.0 / np.log2(idx + 2)
    return 0.0


def ap_at_k(ranklist, gt_items, k=10):
    """
    Average Precision at K.
    Here gt_items is usually a singleton set {gt_item}.
    """
    hits = 0
    sum_prec = 0.0

    for idx, item in enumerate(ranklist[:k], start=1):
        if item in gt_items:
            hits += 1
            sum_prec += hits / idx

    return sum_prec / max(1, min(len(gt_items), k))


@torch.no_grad()
def evaluate_model(
    model,
    eval_candidates,
    device,
    k=10
):
    """
    Evaluate ranking performance on a list of candidate sets.

    Each entry in eval_candidates is:
    {
        "user": int,
        "gt_item": int,
        "candidates": List[int],
        "cold_user": bool
    }

    Returns:
        {
            "overall": {...},
            "warm": {...},
            "cold": {...}
        }
    """
    model.eval()

    overall_hr, overall_ndcg, overall_ap = [], [], []
    warm_hr, warm_ndcg, warm_ap = [], [], []
    cold_hr, cold_ndcg, cold_ap = [], [], []

    for row in eval_candidates:
        user = row["user"]
        gt_item = row["gt_item"]
        candidates = row["candidates"]
        cold_user = row.get("cold_user", False)

        users_tensor = torch.tensor([user] * len(candidates), dtype=torch.long, device=device)
        items_tensor = torch.tensor(candidates, dtype=torch.long, device=device)

        scores = model(users_tensor, items_tensor).detach().cpu().numpy()
        ranked_items = [item for _, item in sorted(zip(scores, candidates), reverse=True)]

        hr = hit_rate_at_k(ranked_items, gt_item, k)
        ndcg = ndcg_at_k(ranked_items, gt_item, k)
        ap = ap_at_k(ranked_items, {gt_item}, k)

        overall_hr.append(hr)
        overall_ndcg.append(ndcg)
        overall_ap.append(ap)

        if cold_user:
            cold_hr.append(hr)
            cold_ndcg.append(ndcg)
            cold_ap.append(ap)
        else:
            warm_hr.append(hr)
            warm_ndcg.append(ndcg)
            warm_ap.append(ap)

    def safe_mean(values):
        return float(np.mean(values)) if len(values) > 0 else None

    metrics = {
        "overall": {
            f"HR@{k}": safe_mean(overall_hr),
            f"NDCG@{k}": safe_mean(overall_ndcg),
            f"MAP@{k}": safe_mean(overall_ap),
            "num_cases": len(overall_hr),
        },
        "warm": {
            f"HR@{k}": safe_mean(warm_hr),
            f"NDCG@{k}": safe_mean(warm_ndcg),
            f"MAP@{k}": safe_mean(warm_ap),
            "num_cases": len(warm_hr),
        },
        "cold": {
            f"HR@{k}": safe_mean(cold_hr),
            f"NDCG@{k}": safe_mean(cold_ndcg),
            f"MAP@{k}": safe_mean(cold_ap),
            "num_cases": len(cold_hr),
        },
    }

    return metrics


# =========================
# 3. Helper functions
# =========================
def get_project_root():
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def get_dataset_paths(project_root, dataset_name):
    if dataset_name == "ml1m":
        processed_dir = os.path.join(project_root, "data", "processed", "ml1m")
        results_dir = os.path.join(project_root, "results", "ml1m")
        train_path = os.path.join(processed_dir, "ml1m_train.csv")
        val_path = os.path.join(processed_dir, "ml1m_val.csv")
        test_path = os.path.join(processed_dir, "ml1m_test.csv")
    elif dataset_name == "lastfm":
        processed_dir = os.path.join(project_root, "data", "processed", "lastfm")
        results_dir = os.path.join(project_root, "results", "lastfm")
        train_path = os.path.join(processed_dir, "lastfm_train.csv")
        val_path = os.path.join(processed_dir, "lastfm_val.csv")
        test_path = os.path.join(processed_dir, "lastfm_test.csv")
    else:
        raise ValueError("dataset_name must be either 'ml1m' or 'lastfm'.")

    os.makedirs(results_dir, exist_ok=True)

    return train_path, val_path, test_path, results_dir


def save_json(obj, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


# =========================
# 4. Main training function
# =========================
def train_one_dataset(args):
    set_seed(args.seed)

    project_root = get_project_root()
    train_path, val_path, test_path, results_dir = get_dataset_paths(project_root, args.dataset)

    print("=" * 60)
    print(f"Dataset: {args.dataset}")
    print("Train path:", train_path)
    print("Val path:", val_path)
    print("Test path:", test_path)
    print("Results dir:", results_dir)
    print("=" * 60)

    # -------------------------
    # Load processed data
    # -------------------------
    print("\nLoading processed data...")
    train_df, val_df, test_df = load_processed_data(train_path, val_path, test_path)

    num_users, num_items = get_num_users_items(train_df, val_df, test_df)

    print(f"Train shape: {train_df.shape}")
    print(f"Val shape: {val_df.shape}")
    print(f"Test shape: {test_df.shape}")
    print(f"Num users: {num_users}")
    print(f"Num items: {num_items}")

    # -------------------------
    # Build evaluation candidates
    # -------------------------
    print("\nBuilding evaluation candidate sets...")
    val_candidates = build_eval_candidates(
        eval_df=val_df,
        train_df=train_df,
        num_items=num_items,
        num_negatives=args.eval_num_neg,
        seed=args.seed,
    )

    test_candidates = build_eval_candidates(
        eval_df=test_df,
        train_df=train_df,
        num_items=num_items,
        num_negatives=args.eval_num_neg,
        seed=args.seed + 1,
    )

    print(f"Validation candidate cases: {len(val_candidates)}")
    print(f"Test candidate cases: {len(test_candidates)}")

    # -------------------------
    # Build model
    # -------------------------
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    print("\nUsing device:", device)

    model = NeuMF(
        num_users=num_users,
        num_items=num_items,
        mf_dim=args.mf_dim,
        mlp_layers=args.mlp_layers,
        dropout=args.dropout,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.BCEWithLogitsLoss()

    # -------------------------
    # Training loop
    # -------------------------
    best_val_metric = -1.0
    best_epoch = -1
    best_model_path = os.path.join(results_dir, f"{args.dataset}_neumf_best.pt")
    history = []

    print("\nStart training...")

    for epoch in range(1, args.epochs + 1):
        # Rebuild dataset each epoch to refresh negative samples
        train_dataset = NCFTrainDataset(
            interactions_df=train_df,
            num_items=num_items,
            num_negatives=args.num_neg,
            seed=args.seed + epoch,
        )
        train_loader = DataLoader(
            train_dataset,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=2,
        )

        model.train()
        running_loss = 0.0

        for batch_users, batch_items, batch_labels in train_loader:
            batch_users = batch_users.to(device)
            batch_items = batch_items.to(device)
            batch_labels = batch_labels.to(device)

            optimizer.zero_grad()
            logits = model(batch_users, batch_items)
            loss = criterion(logits, batch_labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        avg_train_loss = running_loss / len(train_loader)

        # Validation
        val_metrics = evaluate_model(
            model=model,
            eval_candidates=val_candidates,
            device=device,
            k=args.topk,
        )

        val_hr = val_metrics["overall"][f"HR@{args.topk}"]
        val_ndcg = val_metrics["overall"][f"NDCG@{args.topk}"]
        val_map = val_metrics["overall"][f"MAP@{args.topk}"]

        epoch_record = {
            "epoch": epoch,
            "train_loss": avg_train_loss,
            "val_metrics": val_metrics,
        }
        history.append(epoch_record)

        print(
            f"Epoch {epoch:02d}/{args.epochs} | "
            f"Train Loss: {avg_train_loss:.4f} | "
            f"Val HR@{args.topk}: {val_hr:.4f} | "
            f"Val NDCG@{args.topk}: {val_ndcg:.4f} | "
            f"Val MAP@{args.topk}: {val_map:.4f}"
        )

        # Select best model by validation HR@K
        if val_hr is not None and val_hr > best_val_metric:
            best_val_metric = val_hr
            best_epoch = epoch
            torch.save(model.state_dict(), best_model_path)
            print(f"  -> Best model updated and saved to: {best_model_path}")

    # -------------------------
    # Load best model and test
    # -------------------------
    print("\nLoading best model for final test evaluation...")
    model.load_state_dict(torch.load(best_model_path, map_location=device))

    test_metrics = evaluate_model(
        model=model,
        eval_candidates=test_candidates,
        device=device,
        k=args.topk,
    )

    print("\n" + "=" * 60)
    print("Final Results")
    print("=" * 60)
    print(f"Best epoch: {best_epoch}")
    print(f"Best validation HR@{args.topk}: {best_val_metric:.4f}")
    print("\nTest Overall:", test_metrics["overall"])
    print("Test Warm:", test_metrics["warm"])
    print("Test Cold:", test_metrics["cold"])

    # -------------------------
    # Save results
    # -------------------------
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    history_path = os.path.join(results_dir, f"{args.dataset}_neumf_history_{timestamp}.json")
    metrics_path = os.path.join(results_dir, f"{args.dataset}_neumf_metrics_{timestamp}.json")

    result_summary = {
        "dataset": args.dataset,
        "model": "NeuMF",
        "config": {
            "mf_dim": args.mf_dim,
            "mlp_layers": args.mlp_layers,
            "dropout": args.dropout,
            "lr": args.lr,
            "batch_size": args.batch_size,
            "epochs": args.epochs,
            "num_neg": args.num_neg,
            "eval_num_neg": args.eval_num_neg,
            "topk": args.topk,
            "seed": args.seed,
        },
        "best_epoch": best_epoch,
        "best_val_hr": best_val_metric,
        "test_metrics": test_metrics,
        "best_model_path": best_model_path,
    }

    save_json(history, history_path)
    save_json(result_summary, metrics_path)

    print("\nSaved training history to:", history_path)
    print("Saved metrics summary to:", metrics_path)
    print("Saved best model to:", best_model_path)


# =========================
# 5. CLI
# =========================
def parse_args():
    parser = argparse.ArgumentParser(description="Train NeuMF on ML1M or LastFM")

    parser.add_argument("--dataset", type=str, required=True, choices=["ml1m", "lastfm"])
    parser.add_argument("--mf_dim", type=int, default=32)
    parser.add_argument("--mlp_layers", type=int, nargs="+", default=[64, 32, 16, 8])
    parser.add_argument("--dropout", type=float, default=0.1)

    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch_size", type=int, default=1024)
    parser.add_argument("--epochs", type=int, default=20)

    parser.add_argument("--num_neg", type=int, default=4, help="Number of negative samples per positive instance during training")
    parser.add_argument("--eval_num_neg", type=int, default=100, help="Number of sampled negatives per positive instance during evaluation")
    parser.add_argument("--topk", type=int, default=10)

    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cpu", action="store_true", help="Force using CPU even if CUDA is available")

    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train_one_dataset(args)