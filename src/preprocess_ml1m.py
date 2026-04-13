import os
import pandas as pd
import numpy as np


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
        "raw_movieId": unique_items,
        "item": [item2id[i] for i in unique_items]
    })

    return df, user_mapping_df, item_mapping_df


def split_one_user(user_df: pd.DataFrame):
    user_df = user_df.sort_values("timestamp").copy()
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
    # 1. Paths（关键修改）
    # =========================
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    input_path = os.path.join(project_root, "data", "raw", "ml-1m", "ratings.csv")
    output_dir = os.path.join(project_root, "data", "processed", "ml1m")

    ensure_dir(output_dir)

    print("Project root:", project_root)
    print("Input path:", input_path)
    print("Output dir:", output_dir)

    # =========================
    # 2. Load data
    # =========================
    print("\nLoading ratings data...")
    df = pd.read_csv(input_path)

    print(f"Raw shape: {df.shape}")

    # =========================
    # 3. Binarize
    # =========================
    print("Filtering rating >= 4 ...")
    df = df[df["rating"] >= 4].copy()
    df["label"] = 1

    print(f"After filtering: {df.shape}")

    # =========================
    # 4. Reindex
    # =========================
    df, user_map_df, item_map_df = reindex_ids(df, "userId", "movieId")

    # =========================
    # 5. Keep columns
    # =========================
    df = df[["user", "item", "timestamp", "label"]]

    # =========================
    # 6. Remove duplicates
    # =========================
    df = df.sort_values(["user", "item", "timestamp"])
    df = df.drop_duplicates(subset=["user", "item"], keep="last")

    # =========================
    # 7. Split
    # =========================
    print("Splitting per user...")
    df = df.sort_values(["user", "timestamp"]).groupby("user", group_keys=False).apply(split_one_user)
    df = df.reset_index(drop=True)

    # =========================
    # 8. Cold users
    # =========================
    df = mark_cold_users(df, 5)

    # =========================
    # 9. Save
    # =========================
    df = df[["user", "item", "timestamp", "label", "split", "cold_user", "train_interaction_count"]]

    df.to_csv(os.path.join(output_dir, "ml1m_interactions.csv"), index=False)
    df[df["split"] == "train"].to_csv(os.path.join(output_dir, "ml1m_train.csv"), index=False)
    df[df["split"] == "val"].to_csv(os.path.join(output_dir, "ml1m_val.csv"), index=False)
    df[df["split"] == "test"].to_csv(os.path.join(output_dir, "ml1m_test.csv"), index=False)

    user_map_df.to_csv(os.path.join(output_dir, "ml1m_user_mapping.csv"), index=False)
    item_map_df.to_csv(os.path.join(output_dir, "ml1m_item_mapping.csv"), index=False)

    # =========================
    # 10. Stats
    # =========================
    print("\n===== Summary =====")
    print("Users:", df["user"].nunique())
    print("Items:", df["item"].nunique())
    print("Interactions:", len(df))
    print("Split:\n", df["split"].value_counts())
    print("Cold users:\n", df[["user", "cold_user"]].drop_duplicates()["cold_user"].value_counts())

    print("\nDone.")


if __name__ == "__main__":
    main()