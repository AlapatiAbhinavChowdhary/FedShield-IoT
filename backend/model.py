import torch
import torch.nn as nn
import numpy as np

class FTTransformer(nn.Module):
    def __init__(
        self,
        num_features=36,
        num_classes=5,
        d_model=128,
        nhead=8,
        num_layers=6,
        dropout=0.1
    ):
        super().__init__()

        self.feature_weight = nn.Parameter(
            torch.randn(num_features, d_model) * 0.02
        )

        self.feature_bias = nn.Parameter(
            torch.zeros(num_features, d_model)
        )

        self.cls_token = nn.Parameter(
            torch.zeros(1, 1, d_model)
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=512,
            dropout=dropout,
            activation="gelu",
            batch_first=True
        )

        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers
        )

        self.classifier = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, num_classes)
        )

    def forward(self, x):
        batch_size = x.size(0)

        tokens = (
            x.unsqueeze(-1) * self.feature_weight
            + self.feature_bias
        )

        cls_tokens = self.cls_token.expand(
            batch_size, -1, -1
        )

        tokens = torch.cat(
            [cls_tokens, tokens],
            dim=1
        )

        encoded = self.transformer(tokens)

        return self.classifier(encoded[:, 0])


