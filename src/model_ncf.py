import torch
import torch.nn as nn


class NeuMF(nn.Module):
    """
    Neural Collaborative Filtering (NeuMF)

    Structure:
    - GMF branch: element-wise product of user/item embeddings
    - MLP branch: concatenated user/item embeddings through MLP layers
    - Fusion: concatenate GMF output and MLP output, then predict one logit

    Output:
    - raw logits (NOT sigmoid probabilities)
    - use with nn.BCEWithLogitsLoss()
    """

    def __init__(
        self,
        num_users: int,
        num_items: int,
        mf_dim: int = 32,
        mlp_layers: list = None,
        dropout: float = 0.1
    ):
        super().__init__()

        if mlp_layers is None:
            mlp_layers = [64, 32, 16, 8]

        if len(mlp_layers) < 1:
            raise ValueError("mlp_layers must contain at least one layer size.")

        if mlp_layers[0] % 2 != 0:
            raise ValueError(
                "The first MLP layer size must be even, "
                "because it is split into user/item embedding dimensions."
            )

        self.num_users = num_users
        self.num_items = num_items
        self.mf_dim = mf_dim
        self.mlp_layers = mlp_layers
        self.dropout = dropout

        # =========================
        # 1. GMF embeddings
        # =========================
        self.user_emb_gmf = nn.Embedding(num_users, mf_dim)
        self.item_emb_gmf = nn.Embedding(num_items, mf_dim)

        # =========================
        # 2. MLP embeddings
        # =========================
        mlp_embedding_dim = mlp_layers[0] // 2
        self.user_emb_mlp = nn.Embedding(num_users, mlp_embedding_dim)
        self.item_emb_mlp = nn.Embedding(num_items, mlp_embedding_dim)

        # =========================
        # 3. MLP layers
        # =========================
        mlp_modules = []
        input_dim = mlp_layers[0]

        for output_dim in mlp_layers[1:]:
            mlp_modules.append(nn.Linear(input_dim, output_dim))
            mlp_modules.append(nn.ReLU())
            if dropout > 0:
                mlp_modules.append(nn.Dropout(dropout))
            input_dim = output_dim

        self.mlp = nn.Sequential(*mlp_modules)

        # =========================
        # 4. Prediction layer
        # =========================
        predict_dim = mf_dim + mlp_layers[-1]
        self.predict_layer = nn.Linear(predict_dim, 1)

        # =========================
        # 5. Init weights
        # =========================
        self._init_weights()

    def _init_weights(self):
        """
        Initialize embeddings and linear layers.
        """
        nn.init.normal_(self.user_emb_gmf.weight, std=0.01)
        nn.init.normal_(self.item_emb_gmf.weight, std=0.01)
        nn.init.normal_(self.user_emb_mlp.weight, std=0.01)
        nn.init.normal_(self.item_emb_mlp.weight, std=0.01)

        for module in self.mlp:
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)

        nn.init.kaiming_uniform_(self.predict_layer.weight, a=1, nonlinearity="sigmoid")
        nn.init.zeros_(self.predict_layer.bias)

    def forward(self, user: torch.Tensor, item: torch.Tensor) -> torch.Tensor:
        """
        Args:
            user: tensor of shape [batch_size]
            item: tensor of shape [batch_size]

        Returns:
            logits: tensor of shape [batch_size]
        """
        # =========================
        # 1. GMF branch
        # =========================
        user_gmf = self.user_emb_gmf(user)   # [B, mf_dim]
        item_gmf = self.item_emb_gmf(item)   # [B, mf_dim]
        gmf_output = user_gmf * item_gmf     # element-wise product, [B, mf_dim]

        # =========================
        # 2. MLP branch
        # =========================
        user_mlp = self.user_emb_mlp(user)   # [B, mlp_emb_dim]
        item_mlp = self.item_emb_mlp(item)   # [B, mlp_emb_dim]
        mlp_input = torch.cat([user_mlp, item_mlp], dim=-1)  # [B, mlp_layers[0]]
        mlp_output = self.mlp(mlp_input)     # [B, mlp_layers[-1]]

        # =========================
        # 3. Fusion
        # =========================
        fusion = torch.cat([gmf_output, mlp_output], dim=-1)  # [B, mf_dim + mlp_last]
        logits = self.predict_layer(fusion).squeeze(-1)       # [B]

        return logits

    def predict_proba(self, user: torch.Tensor, item: torch.Tensor) -> torch.Tensor:
        """
        Return sigmoid probabilities instead of logits.
        Useful for debugging / inspection, but training should use forward() + BCEWithLogitsLoss.
        """
        logits = self.forward(user, item)
        probs = torch.sigmoid(logits)
        return probs