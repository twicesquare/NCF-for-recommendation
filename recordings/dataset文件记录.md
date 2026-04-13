# 专门给你后面的 **NCF / NeuMF 训练**用的，支持：

- 读取你前面生成的 `ml1m_train.csv` / `lastfm_train.csv`
- 构造训练用正负样本
- negative sampling
- PyTorch `Dataset`
- 评估时生成候选集

# 这个文件在干什么

你可以把它理解成 4 个功能块。

------

## 1. `NCFTrainDataset`

这是训练时最核心的类。

它会把训练集里每个正样本：

```
(user, item, 1)
```

扩成：

```
(user, positive_item, 1)
(user, negative_item_1, 0)
(user, negative_item_2, 0)
...
```

比如你设置：

```
num_negatives = 4
```

那每个正样本就会变成：

- 1 个正样本
- 4 个负样本

总共 5 条训练样本。

------

## 2. `refresh_negative_samples()`

这个很重要。

训练 NCF 时，通常每个 epoch 都重新采样负样本，而不是永远用同一批负样本。
 所以你后面训练时要这样写：

```
train_dataset.refresh_negative_samples()
```

每个 epoch 开头调一次。

------

## 3. `build_user_item_set(df)`

这个函数会构造：

```
{user: set(items)}
```

例如：

```
{
    0: {1, 5, 8},
    1: {2, 4},
    2: {3, 7, 9}
}
```

它的作用是：

- 训练时避免把用户看过的 item 采成负样本
- 评估时避免把用户已知交互 item 混进负样本候选集

------

## 4. `build_eval_candidates(...)`

这个是给后面评估用的。

对于验证集 / 测试集中的每个正样本，它会生成：

- 1 个 ground truth item
- 100 个负样本（默认）

最后形成：

```
{
    "user": 12,
    "gt_item": 98,
    "candidates": [.... 101 个候选 item ....],
    "cold_user": False
}
```

后面模型会对这些候选 item 打分，然后算：

- HR@10
- NDCG@10
- MAP@10



**后面用法会像这样**：

```
from src.dataset import load_processed_data, get_num_users_items, NCFTrainDataset

train_df, val_df, test_df = load_processed_data(train_path, val_path, test_path)
num_users, num_items = get_num_users_items(train_df, val_df, test_df)

train_dataset = NCFTrainDataset(
    interactions_df=train_df,
    num_items=num_items,
    num_negatives=4
)
```



# 为什么训练只用 train_df

因为：

- train 负责模型学习
- val / test 只负责评估

所以 `NCFTrainDataset` 只吃 `train_df`。

而 `build_eval_candidates(...)` 则会用：

- `eval_df`：当前要评估的 val 或 test
- `train_df`：用于排除用户训练阶段已经见过的 item

# 之后会用到的训练逻辑

后面在 `train_ncf.py` 里你会这样写：

```
from torch.utils.data import DataLoader
from src.dataset import NCFTrainDataset

train_dataset = NCFTrainDataset(train_df, num_items=num_items, num_negatives=4)
train_loader = DataLoader(train_dataset, batch_size=1024, shuffle=True)

for epoch in range(num_epochs):
    train_dataset.refresh_negative_samples()
    train_loader = DataLoader(train_dataset, batch_size=1024, shuffle=True)

    for users, items, labels in train_loader:
        ...
```

这就是标准用法。