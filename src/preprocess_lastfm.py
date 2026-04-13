import os
import pandas as pd
import numpy as np


RANDOM_SEED = 42


def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def reindex_ids(df: pd.DataFrame, user_col: str, item_col: str):
    unique_users = sorted(df[user_col].unique())
    unique_items = sorted(df[item_col].unique())

    user2id = {u: idx for idx, u in enumerate(unique_users)}
    item2id = {i: idx for idx, i in enumerate(unique_items)}

    df = df.copy()
    df["user"] = df[user_col].map(user2id)
    df["item"] = df[item_col].map(item2id)

    user_mapping_df = pd.DataFrame({
        "raw_userId": unique_users,
        "user": [user2id[u] for u in unique_users]
    })

    item_mapping_df = pd.DataFrame({
        "raw_artistId": unique_items,
        "item": [item2id[i] for i in unique_items]
    })

    return df, user_mapping_df, item_mapping_df


def split_one_user_random(user_df: pd.DataFrame, seed: int = RANDOM_SEED):
    """
    Pseudo split for datasets without timestamps.
    For each user:
    - shuffle interactions with a fixed random seed
    - split into 80/10/10

    Special cases:
    - n == 1 -> train
    - n == 2 -> train, test
    - n >= 3 -> try to keep at least 1 val and 1 test
    """
    user_df = user_df.sample(frac=1, random_state=seed).copy()
    n = len(user_df)

    if n == 1:
        split_labels = ["train"]
    elif n == 2:
        split_labels = ["train", "test"]
    else:
        train_end = int(n * 0.8)
        val_end = int(n * 0.9)

        if train_end < 1:
            train_end = 1
        if val_end <= train_end:
            val_end = train_end + 1
        if val_end >= n:
            val_end = n - 1

        split_labels = (
            ["train"] * train_end
            + ["val"] * (val_end - train_end)
            + ["test"] * (n - val_end)
        )

    user_df["split"] = split_labels
    return user_df


def mark_cold_users(df: pd.DataFrame, min_train_interactions: int = 5):
    train_counts = (
        df[df["split"] == "train"]
        .groupby("user")
        .size()
        .reset_index(name="train_interaction_count")
    )

    df = df.merge(train_counts, on="user", how="left")
    df["train_interaction_count"] = df["train_interaction_count"].fillna(0).astype(int)
    df["cold_user"] = df["train_interaction_count"] < min_train_interactions
    return df


def main():
    # =========================
    # 1. Paths
    # =========================
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    input_path = os.path.join(project_root, "data", "raw", "lastfm", "user_artists.dat")
    output_dir = os.path.join(project_root, "data", "processed", "lastfm")

    ensure_dir(output_dir)

    print("Project root:", project_root)
    print("Input path:", input_path)
    print("Output dir:", output_dir)

    # =========================
    # 2. Load data
    # =========================
    print("\nLoading Last.fm user_artists data...")
    df = pd.read_csv(input_path, sep="\t")

    expected_cols = {"userID", "artistID", "weight"}
    if not expected_cols.issubset(df.columns):
        raise ValueError(
            f"Input file must contain columns: {expected_cols}, "
            f"but got: {set(df.columns)}"
        )

    print(f"Raw shape: {df.shape}")
    print("Raw columns:", list(df.columns))

    # =========================
    # 3. Keep positive interactions
    # =========================
    print("\nFiltering positive interactions (weight > 0)...")
    df = df[df["weight"] > 0].copy()
    df["label"] = 1

    print(f"After filtering: {df.shape}")

    # =========================
    # 4. Reindex user/item
    # =========================
    print("\nReindexing user and item IDs...")
    df, user_map_df, item_map_df = reindex_ids(df, user_col="userID", item_col="artistID")

    # =========================
    # 5. Keep useful columns
    # =========================
    # Keep weight only as auxiliary info; model input later uses implicit label
    df = df[["user", "item", "weight", "label"]].copy()

    # user_artists.dat should already be unique on (userID, artistID),
    # but we keep a dedup step for safety.
    print("\nRemoving duplicate user-item pairs if any...")
    before_dedup = len(df)
    df = df.drop_duplicates(subset=["user", "item"], keep="last").copy()
    after_dedup = len(df)

    print(f"Removed {before_dedup - after_dedup} duplicate user-item interactions.")
    print(f"Shape after deduplication: {df.shape}")

    # =========================
    # 6. Pseudo split per user
    # =========================
    print("\nPerforming per-user pseudo split (fixed random seed)...")
    df = (
        df.groupby("user", group_keys=False)
        .apply(lambda x: split_one_user_random(x, seed=RANDOM_SEED))
        .reset_index(drop=True)
    )

    # =========================
    # 7. Mark cold-start users
    # =========================
    print("\nMarking cold-start users...")
    df = mark_cold_users(df, min_train_interactions=5)

    # =========================
    # 8. Final columns
    # =========================
    # To keep the schema close to ml1m, we include weight as an auxiliary column.
    # No timestamp exists in this dataset.
    df = df[["user", "item", "weight", "label", "split", "cold_user", "train_interaction_count"]]

    # =========================
    # 9. Save outputs
    # =========================
    full_output_path = os.path.join(output_dir, "lastfm_interactions.csv")
    train_output_path = os.path.join(output_dir, "lastfm_train.csv")
    val_output_path = os.path.join(output_dir, "lastfm_val.csv")
    test_output_path = os.path.join(output_dir, "lastfm_test.csv")
    user_map_path = os.path.join(output_dir, "lastfm_user_mapping.csv")
    item_map_path = os.path.join(output_dir, "lastfm_item_mapping.csv")
    stats_path = os.path.join(output_dir, "lastfm_stats.txt")

    df.to_csv(full_output_path, index=False)
    df[df["split"] == "train"].to_csv(train_output_path, index=False)
    df[df["split"] == "val"].to_csv(val_output_path, index=False)
    df[df["split"] == "test"].to_csv(test_output_path, index=False)

    user_map_df.to_csv(user_map_path, index=False)
    item_map_df.to_csv(item_map_path, index=False)

    # =========================
    # 10. Summary
    # =========================
    num_users = df["user"].nunique()
    num_items = df["item"].nunique()
    num_interactions = len(df)

    split_counts = df["split"].value_counts().to_dict()
    cold_counts = df[["user", "cold_user"]].drop_duplicates()["cold_user"].value_counts().to_dict()

    stats_text = []
    stats_text.append("Last.fm HetRec 2K Preprocessing Summary")
    stats_text.append("=" * 40)
    stats_text.append(f"Users: {num_users}")
    stats_text.append(f"Items (artists): {num_items}")
    stats_text.append(f"Interactions: {num_interactions}")
    stats_text.append(f"Split counts: {split_counts}")
    stats_text.append(f"Cold-user counts: {cold_counts}")
    stats_text.append(f"Random seed for pseudo split: {RANDOM_SEED}")
    stats_text.append(f"Full output: {full_output_path}")
    stats_text.append(f"Train output: {train_output_path}")
    stats_text.append(f"Val output: {val_output_path}")
    stats_text.append(f"Test output: {test_output_path}")
    stats_text.append(f"User mapping: {user_map_path}")
    stats_text.append(f"Item mapping: {item_map_path}")

    stats_text = "\n".join(stats_text)

    print("\n" + stats_text)

    with open(stats_path, "w", encoding="utf-8") as f:
        f.write(stats_text)

    print("\nDone.")


if __name__ == "__main__":
    main()