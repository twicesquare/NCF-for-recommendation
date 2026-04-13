import os
import json
import argparse

import numpy as np
import pandas as pd
import torch

from src.dataset import (
    load_processed_data,
    get_num_users_items,
    build_eval_candidates,
)
from src.model_ncf import NeuMF


# =========================
# Metrics
# =========================
def hit_rate_at_k(ranklist, gt_item, k=10):
    return 1.0 if gt_item in ranklist[:k] else 0.0


def ndcg_at_k(ranklist, gt_item, k=10):
    if gt_item in ranklist[:k]:
        idx = ranklist[:k].index(gt_item)
        return 1.0 / np.log2(idx + 2)
    return 0.0


def ap_at_k(ranklist, gt_items, k=10):
    hits = 0
    sum_prec = 0.0
    for idx, item in enumerate(ranklist[:k], start=1):
        if item in gt_items:
            hits += 1
            sum_prec += hits / idx
    return sum_prec / max(1, min(len(gt_items), k))


@torch.no_grad()
def evaluate_model(model, eval_candidates, device, k=10):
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

        scores = model(users_tensor, items_tensor).cpu().numpy()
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

    def safe_mean(x):
        return float(np.mean(x)) if len(x) > 0 else None

    return {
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


# =========================
# Helper
# =========================
def get_project_root():
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def get_paths(project_root, dataset):
    if dataset == "ml1m":
        base = os.path.join(project_root, "data", "processed", "ml1m")
        model_path = os.path.join(project_root, "results", "ml1m", "ml1m_neumf_best.pt")
    else:
        base = os.path.join(project_root, "data", "processed", "lastfm")
        model_path = os.path.join(project_root, "results", "lastfm", "lastfm_neumf_best.pt")

    return (
        os.path.join(base, f"{dataset}_train.csv"),
        os.path.join(base, f"{dataset}_val.csv"),
        os.path.join(base, f"{dataset}_test.csv"),
        model_path,
    )


# =========================
# Main
# =========================
def main(args):
    project_root = get_project_root()

    train_path, val_path, test_path, model_path = get_paths(project_root, args.dataset)

    print("Loading data...")
    train_df, val_df, test_df = load_processed_data(train_path, val_path, test_path)

    num_users, num_items = get_num_users_items(train_df, val_df, test_df)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("Loading model...")
    model = NeuMF(num_users, num_items)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)

    print("Building candidates...")
    val_candidates = build_eval_candidates(val_df, train_df, num_items)
    test_candidates = build_eval_candidates(test_df, train_df, num_items)

    print("\nEvaluating on validation set...")
    val_metrics = evaluate_model(model, val_candidates, device, args.topk)

    print("\nEvaluating on test set...")
    test_metrics = evaluate_model(model, test_candidates, device, args.topk)

    print("\n===== RESULTS =====")
    print("Validation:", val_metrics["overall"])
    print("Test:", test_metrics["overall"])
    print("Test Warm:", test_metrics["warm"])
    print("Test Cold:", test_metrics["cold"])

    # save
    save_path = os.path.join(
        project_root,
        "results",
        args.dataset,
        f"{args.dataset}_evaluation.json",
    )

    with open(save_path, "w") as f:
        json.dump({
            "val": val_metrics,
            "test": test_metrics
        }, f, indent=2)

    print("\nSaved to:", save_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, required=True, choices=["ml1m", "lastfm"])
    parser.add_argument("--topk", type=int, default=10)

    args = parser.parse_args()
    main(args)