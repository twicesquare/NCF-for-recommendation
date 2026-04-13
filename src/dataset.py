import random
from typing import Dict, List, Set, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


class NCFTrainDataset(Dataset):
    """
    PyTorch Dataset for NCF training with on-the-fly negative sampling.

    Each positive interaction (user, item, label=1) is paired with
    num_negatives sampled negative items (label=0).
    """

    def __init__(
        self,
        interactions_df: pd.DataFrame,
        num_items: int,
        num_negatives: int = 4,
        user_item_set: Dict[int, Set[int]] = None,
        seed: int = 42
    ):
        """
        Args:
            interactions_df: training interactions dataframe, must contain columns:
                             ['user', 'item', 'label']
            num_items: total number of items
            num_negatives: number of negative samples per positive instance
            user_item_set: dictionary {user: set(items user interacted with)}
                           if None, it will be built from interactions_df
            seed: random seed
        """
        self.interactions_df = interactions_df.copy()
        self.num_items = num_items
        self.num_negatives = num_negatives
        self.seed = seed

        required_cols = {"user", "item", "label"}
        if not required_cols.issubset(self.interactions_df.columns):
            raise ValueError(
                f"interactions_df must contain columns {required_cols}, "
                f"but got {set(self.interactions_df.columns)}"
            )

        self.interactions_df = self.interactions_df.reset_index(drop=True)

        if user_item_set is None:
            self.user_item_set = build_user_item_set(self.interactions_df)
        else:
            self.user_item_set = user_item_set

        self.samples = []
        self._build_samples()

    def _build_samples(self):
        """
        Build positive + negative training samples.
        """
        random.seed(self.seed)
        np.random.seed(self.seed)

        samples = []

        for _, row in self.interactions_df.iterrows():
            user = int(row["user"])
            item = int(row["item"])

            # positive sample
            samples.append((user, item, 1.0))

            # negative samples
            for _ in range(self.num_negatives):
                neg_item = np.random.randint(self.num_items)
                while neg_item in self.user_item_set[user]:
                    neg_item = np.random.randint(self.num_items)
                samples.append((user, int(neg_item), 0.0))

        self.samples = samples

    def refresh_negative_samples(self):
        """
        Re-sample negatives.
        Call this once per epoch during training for better robustness.
        """
        self._build_samples()

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx: int):
        user, item, label = self.samples[idx]
        return (
            torch.tensor(user, dtype=torch.long),
            torch.tensor(item, dtype=torch.long),
            torch.tensor(label, dtype=torch.float32),
        )


def build_user_item_set(df: pd.DataFrame) -> Dict[int, Set[int]]:
    """
    Build {user: set(interacted_items)} from dataframe.
    """
    user_item_set = (
        df.groupby("user")["item"]
        .apply(lambda x: set(map(int, x.tolist())))
        .to_dict()
    )
    return user_item_set


def build_user_item_dict(df: pd.DataFrame) -> Dict[int, List[int]]:
    """
    Build {user: [interacted_items]} from dataframe.
    """
    user_item_dict = (
        df.groupby("user")["item"]
        .apply(lambda x: list(map(int, x.tolist())))
        .to_dict()
    )
    return user_item_dict


def load_processed_data(train_path: str, val_path: str, test_path: str):
    """
    Load processed train/val/test csv files.
    """
    train_df = pd.read_csv(train_path)
    val_df = pd.read_csv(val_path)
    test_df = pd.read_csv(test_path)

    return train_df, val_df, test_df


def get_num_users_items(*dfs: pd.DataFrame) -> Tuple[int, int]:
    """
    Compute total number of users and items across multiple dataframes.
    """
    all_users = set()
    all_items = set()

    for df in dfs:
        all_users.update(df["user"].unique().tolist())
        all_items.update(df["item"].unique().tolist())

    num_users = max(all_users) + 1
    num_items = max(all_items) + 1

    return num_users, num_items


def sample_negative_items_for_user(
    user: int,
    num_items: int,
    user_item_set: Dict[int, Set[int]],
    num_negatives: int = 100,
    seed: int = 42
) -> List[int]:
    """
    Sample negative items for one user for evaluation.

    Returns a list of items the user has NOT interacted with.
    """
    rng = np.random.default_rng(seed)
    negatives = set()

    interacted_items = user_item_set.get(user, set())

    while len(negatives) < num_negatives:
        item = int(rng.integers(0, num_items))
        if item not in interacted_items:
            negatives.add(item)

    return list(negatives)


def build_eval_candidates(
    eval_df: pd.DataFrame,
    train_df: pd.DataFrame,
    num_items: int,
    num_negatives: int = 100,
    seed: int = 42
) -> List[dict]:
    """
    Build evaluation candidates for ranking metrics.

    For each positive interaction in eval_df:
        candidates = [ground_truth_item] + sampled_negative_items

    Returns:
        List[{
            "user": int,
            "gt_item": int,
            "candidates": List[int],
            "cold_user": bool
        }]
    """
    required_cols = {"user", "item"}
    if not required_cols.issubset(eval_df.columns):
        raise ValueError(
            f"eval_df must contain columns {required_cols}, "
            f"but got {set(eval_df.columns)}"
        )

    train_user_item_set = build_user_item_set(train_df)

    eval_rows = []
    rng = np.random.default_rng(seed)

    for _, row in eval_df.iterrows():
        user = int(row["user"])
        gt_item = int(row["item"])
        cold_user = bool(row["cold_user"]) if "cold_user" in row else False

        interacted_items = train_user_item_set.get(user, set())
        negatives = set()

        while len(negatives) < num_negatives:
            neg_item = int(rng.integers(0, num_items))
            if neg_item != gt_item and neg_item not in interacted_items:
                negatives.add(neg_item)

        candidates = list(negatives) + [gt_item]

        eval_rows.append({
            "user": user,
            "gt_item": gt_item,
            "candidates": candidates,
            "cold_user": cold_user
        })

    return eval_rows