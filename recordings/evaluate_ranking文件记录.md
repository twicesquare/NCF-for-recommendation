# 文件作用

- 单独加载 **已训练好的模型**
- 在 **val / test 上评估**
- 输出：
  - HR@K
  - NDCG@K
  - MAP@K
- 支持：
  - overall / warm / cold

# 怎么用

## 1、先训练（你已经做了）

```
python -m src.train_ncf --dataset ml1m
```

------

## 2、单独评估

```
python -m src.evaluate_ranking --dataset ml1m
```

或：

```
python -m src.evaluate_ranking --dataset lastfm
```

# 这个文件的意义

你现在有两种评估方式：

| 方式                  | 用途                           |
| --------------------- | ------------------------------ |
| train_ncf.py 内置评估 | 训练过程中选模型               |
| evaluate_ranking.py   | **最终报告结果（推荐用这个）** |

------

## 为什么一定要拆这个文件

老师会更喜欢你这样：

👉 **训练和评估分离**

因为：

- 更工程化
- 更可复现
- 更清晰