**model_ncf.py**

**NeuMF / NCF 主模型**，包含：

- GMF branch
- MLP branch
- NeuMF fusion
- 输出 logits
- 可直接配合 `BCEWithLogitsLoss`

## 1. GMF branch

这部分学的是“用户和物品的线性交互”：

```
gmf_output = user_gmf * item_gmf
```

就是逐元素相乘。

------

## 2. MLP branch

这部分学的是“用户和物品更复杂的非线性交互”：

```
mlp_input = torch.cat([user_mlp, item_mlp], dim=-1)
mlp_output = self.mlp(mlp_input)
```

------

## 3. Fusion

最后把两部分拼起来：

```
fusion = torch.cat([gmf_output, mlp_output], dim=-1)
logits = self.predict_layer(fusion)
```

输出一个 logit，用于二分类：

- 1：用户会喜欢 / 会交互
- 0：用户不会喜欢 / 没交互

------

# 为什么返回的是 logits，不是概率

因为后面训练时我们会用：

```
criterion = nn.BCEWithLogitsLoss()
```

这个 loss 要求输入是 **raw logits**，不能提前 sigmoid。

所以：

- `forward()` 返回 logits
- `predict_proba()` 才返回 sigmoid 后的概率