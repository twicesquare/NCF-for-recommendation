```
!python -m src.train_ncf --dataset lastfm --epochs 20 --lr 0.0005 --dropout 0.0
```



# 一、先给结论（重要）

👉 你的 Last.fm 结果：

```
HR@10 ≈ 0.764
NDCG@10 ≈ 0.602
MAP@10 ≈ 0.550
```

👉 **数值很高，但这是“正常的高”，不是异常**

------

# 🧠 二、为什么 Last.fm 明显比 ML1M 好？

核心原因就一句话：

👉 **Last.fm 任务更“容易”**

------

## 🔍 原因 1：数据结构不同（关键）

你用的是
 👉 HetRec 2011 Last.fm 2K

它的特点是：

```
每个用户 ≈ 49 个交互
```

而且：

👉 这些是“最常听的 artist”（不是随机评分）

------

## 对比 ML1M

| 数据集  | 本质                          |
| ------- | ----------------------------- |
| ML1M    | 用户给电影评分（偏 noisy）    |
| Last.fm | 用户最常听的 artist（强偏好） |

👉 Last.fm 的信号更“干净”

------

🔥 结果就是：

👉 模型更容易学到：

```
用户 = 喜欢的音乐风格
```

------

## 🔍 原因 2：你用了 pseudo split（非常关键）

你做了：

```
随机 shuffle + 80/10/10
```

👉 这意味着：

- train / test 分布几乎一致
- 没有真正的“时间泛化”

------

对比 ML1M

ML1M 是：

```
按时间切分
```

👉 更接近真实推荐场景（难）

------

所以：

👉 Last.fm 结果高是“设计决定的”，不是模型突然变强

------

## 🔍 原因 3：implicit 数据更容易

Last.fm：

```
weight > 0 → 全是正反馈
```

👉 没有：

- 1星 / 2星 / 3星这种噪声

------

# 📊 三、你这个结果是否合理？

非常合理，而且：

👉 **在你当前 pipeline 下是“正常偏优秀水平”**

------

##  一个经验区间（给你参考）

Last.fm（这种设定）：

| 指标    | 常见范围    |
| ------- | ----------- |
| HR@10   | 0.70 – 0.80 |
| NDCG@10 | 0.50 – 0.65 |
| MAP@10  | 0.45 – 0.60 |

👉 你：

```
HR@10 = 0.764 ✔
NDCG@10 = 0.601 ✔
MAP@10 = 0.549 ✔
```

👉 **完全在优秀区间**

------

# ⚠️ 四、Cold user 结果

你现在：

```
num_cases = 8
```

👉 只有 8 个用户

所以：

```
HR@10 = 0.375
```

👉 **完全不可信（必须在报告里写）**

------

## 📌 报告里必须写：

直接用👇：

```
The number of cold-start users in the Last.fm dataset is extremely small (only 8 cases in the test set), making the cold-start evaluation statistically unreliable.
```

------

# 🚀 五、这组结果说明什么（报告重点）

你现在可以写出一个很好的分析：

------

## 📌 结论 1（非常重要）

```
The NeuMF model achieves significantly higher performance on the Last.fm dataset compared to MovieLens 1M.
```

------

## 📌 结论 2（关键分析）

```
This improvement is mainly due to the nature of the dataset:

- Last.fm interactions are implicit and reflect strong user preferences.
- The dataset is relatively dense with consistent interaction counts per user.
- The pseudo-random split results in similar distributions between training and test sets.

These factors make the recommendation task easier compared to the more realistic temporal split used in MovieLens.
```

------

## 📌 结论 3（加分点🔥）

```
This highlights that evaluation protocols and dataset characteristics play a critical role in recommender system performance, and higher scores do not necessarily imply a more powerful model.
```

👉 这句话非常加分（老师喜欢）

------

# ⚠️ 六、你现在最需要避免的误区

不要写：

```
NCF 在 Last.fm 上表现更好，因此模型更强
```

👉 ❌ 错

------

要写：

```
Last.fm 更容易
```

👉 ✔ 正确