# 简介

这个文件会把你前面写好的：

- `dataset.py`
- `model_ncf.py`

全部串起来，并支持：

- **ML1M / LastFM 通用**
- 自动加载处理后的 train / val / test
- 每个 epoch 重新 negative sampling
- 在 val 上选 best model
- 最后在 test 上评估
- 输出日志
- 保存模型与指标结果

# 怎么运行

你现在在项目根目录下，可以直接这样跑：

## 先跑 MovieLens

```
python -m src.train_ncf --dataset ml1m

# in colab
!python -m src.train_ncf --dataset ml1m --epochs 20
```

## 再跑 Last.fm

```
python -m src.train_ncf --dataset lastfm

# in colab
!python -m src.train_ncf --dataset lastfm --epochs 20
```

------

# 如果你想先快速试跑

先只跑 3 个 epoch 看能不能通：

```
python -m src.train_ncf --dataset ml1m --epochs 3
```

或者：

```
python -m src.train_ncf --dataset lastfm --epochs 3
```

这个很推荐，先确认 pipeline 全部打通。

------

# 训练后会输出什么

会在：

## MovieLens

```
results/ml1m/
```

## Last.fm

```
results/lastfm/
```

生成：

- `*_neumf_best.pt`：最佳模型参数
- `*_neumf_history_时间戳.json`：每个 epoch 的训练记录
- `*_neumf_metrics_时间戳.json`：最终指标汇总

# 做了什么

## 1. 训练阶段

每个 epoch 都会重新生成负样本：

```
train_dataset = NCFTrainDataset(..., seed=args.seed + epoch)
```

这就实现了**每 epoch negative sampling**。

------

## 2. 验证阶段

在 val 上算：

- `HR@10`
- `NDCG@10`
- `MAP@10`

并且分：

- overall
- warm
- cold

------

## 3. 模型选择

当前版本是按：

```
validation HR@10
```

选 best model。

这个是最常见、最稳妥的做法。



# 测试结果

##  一、先看核心指标（是否正常）

你现在：

```
Val HR@10 ≈ 0.61
Test HR@10 ≈ 0.54
NDCG@10 ≈ 0.29
MAP@10 ≈ 0.21
```

### 这代表什么？

在推荐系统里：

- HR@10 ≈ 0.5+
- NDCG@10 ≈ 0.25–0.35

 **就是“模型已经学到有效信号”的水平**

------

## 二、逐项分析

### HR@10

```
Val: 0.6143
Test: 0.5435
```

✔ 正常现象：

- val > test（没有过拟合迹象）
- 数值在合理区间

👉 说明模型不是乱猜，而是真的在学习用户偏好

------

### NDCG@10

```
0.2879
```

👉 正常范围：

```
0.25 – 0.35（3 epoch）
```

说明：

- 排名质量还不错
- 正样本在 Top-K 里位置不算太靠后

------

### MAP@10

```
0.2104
```

👉 也很合理：

- MAP 比 NDCG 更严格
- 通常会更低

------

## 三、Cold / Warm 分析（重点）

你现在：

```
Warm users: 60191
Cold users: 21
```

------

### Cold users 结果：

```
HR@10: 0.5714
```

看起来比 overall 还高，但：

👉 **完全不可信（样本太少）**

因为：

```
num_cases = 21
```

👉 21 个样本统计意义几乎为 0

------

### 报告里你必须写：

可以直接用👇：

```
The number of cold-start users in MovieLens 1M is very small (only 21 test cases), 
so the cold-start evaluation results are not statistically reliable.
```

------

## 四、最关键判断：模型是否“真的 work”

答案是：

👉 **YES，而且 pipeline 是完全正确的**

你已经验证了：

✔ 数据处理没问题
 ✔ negative sampling 正常
 ✔ 模型 forward 正常
 ✔ loss 能下降
 ✔ ranking metrics 有意义
 ✔ val/test 区分合理

