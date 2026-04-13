# LASTFM数据集的一个“坑”

## ❗ 没有时间戳

你应该已经注意到：

```
user_artists.dat
没有 timestamp
```

------

## 这会影响你什么？

课程要求是：

> user-wise temporal split（按时间切分）

但这个数据集：
 👉 做不了严格时间切分

------

## 正确处理方式（报告必须写！）

你应该这样处理：

### 方法：伪时间切分（pseudo split）

```
# 对每个用户的 artist 列表
shuffle(固定随机种子)

80% -> train  
10% -> val  
10% -> test
```

------

## 报告中必须写这句话（可以直接用）

没有时间戳问题：

> The Last.fm HetRec dataset does not contain temporal information for user–artist interactions. Therefore, we approximate chronological splitting by randomly partitioning interactions per user with a fixed random seed (80/10/10), which may slightly weaken temporal realism.

这句话非常加分，因为：

- 说明你理解数据限制
- 没有“假装有时间”

冷启动太少问题

> In the Last.fm dataset, most users have a relatively similar number of interactions (around 49 on average), leading to approximately 40 training interactions per user after the 80/10/10 split. As a result, only a very small fraction of users fall into the cold-start category (fewer than 5 training interactions), which limits the significance of cold-start evaluation on this dataset.

# **`preprocess_lastfm.py` 的完整可运行版本**

- 输入：`data/raw/lastfm/user_artists.dat`
- 输出：`data/processed/lastfm/`
- 用 `weight > 0` 作为正反馈
- 没有 timestamp，所以做**固定随机种子的 pseudo split**
- 标记 `cold_user`

# 每个输出文件的列

`lastfm_interactions.csv`

```
user,item,weight,label,split,cold_user,train_interaction_count
```

说明：

- `user`：重编码后的用户 id
- `item`：重编码后的 artist id
- `weight`：原始听歌次数
- `label`：恒为 1，表示正反馈
- `split`：`train / val / test`
- `cold_user`：是否冷启动用户
- `train_interaction_count`：该用户在训练集中有多少交互

# 你需要知道的设计点

## 1. 为什么保留 `weight`

虽然 NCF 后面按 implicit 训练，`label` 就够了，但保留 `weight` 有两个好处：

- 报告里可以描述数据分布
- 后面如果你想加 popularity baseline 或分析高频艺术家，更方便

## 2. 为什么不用 timestamp 列

因为 `user_artists.dat` 本身没有 timestamp。
 所以这里不硬加一个假的时间列，避免后面写报告说不清。

# 报告里以后要写的那句

这一步做完后，你后面在报告里可以这样写：

> The Last.fm HetRec 2K dataset does not provide timestamps for user–artist listening interactions in `user_artists.dat`. Therefore, we use a per-user pseudo-chronological split by randomly shuffling each user’s interactions with a fixed seed and partitioning them into 80%/10%/10% for train/validation/test.

# 整体结果：**完全正确**

我们逐项对一下官方统计👇

你现在是：

- Users: **1892**
- Items: **17632**
- Interactions: **92834**

这和 **HetRec 2011 Last.fm 2K** 官方 readme 是一致的：

- 1892 users
- 17632 artists
- 92834 interactions

👉 **100%对齐，说明你预处理没有丢数据**

------

## split 比例

你现在：

- train: 74249 → **80.0%**
- val: 9275 → **10.0%**
- test: 9310 → **10.0%**

👉 完美 80/10/10

------

## cold users

- cold: 16
- warm: 1876

👉 这个也合理（Last.fm 其实挺 dense）

------

# 重点问题：为什么 `train_interaction_count 全是 40`

这个问题问得非常好，而且：

👉 **这是正常现象，不是 bug**

但你必须理解原因（面试 / 报告会问到）

------

## 原因分析（核心）

Last.fm 数据的一个特点：

每个用户大约有：

```
平均 ≈ 49 条交互
```

（官方写的：avg. 49.067 artists per user）

------

你做了：

```
80% train
```

所以：

```
49 × 0.8 ≈ 39.2 ≈ 40
```

👉 所以几乎每个用户：

```
train_interaction_count ≈ 40
```

------

**为什么会**“**几乎全部都是** **40**”

因为这个数据集：

👉 **每个用户的交互数非常接近**

不像 MovieLens：

- 有人看 10 部
- 有人看 1000 部

Last.fm 这个版本是：

👉 每个用户“top artists 列表”，长度都差不多