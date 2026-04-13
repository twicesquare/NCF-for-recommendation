from src.model_ncf import NeuMF
import torch

model = NeuMF(num_users=100, num_items=200)

users = torch.tensor([0, 1, 2, 3], dtype=torch.long)
items = torch.tensor([10, 20, 30, 40], dtype=torch.long)

logits = model(users, items)
print(logits)
print(logits.shape)