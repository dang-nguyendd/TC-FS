
import torch
import torch.nn as nn
import torch.nn.functional as F

from xlstm import (
    xLSTMBlockStack,
    xLSTMBlockStackConfig,
    mLSTMBlockConfig,
    mLSTMLayerConfig,
    sLSTMBlockConfig,
    sLSTMLayerConfig,
    FeedForwardConfig,
)


class PhysicsInformedxLSTM(nn.Module):

    def __init__(
        self,
        input_features,
        physics_features=6,
        embedding_dim=128,
        num_blocks=3,
        num_heads=4,
        context_length=12,
    ):
        super().__init__()

        self.input_projection = nn.Linear(
            input_features, embedding_dim
        )

        cfg = xLSTMBlockStackConfig(
            mlstm_block=mLSTMBlockConfig(
                mlstm=mLSTMLayerConfig(
                    conv1d_kernel_size=4,
                    qkv_proj_blocksize=4,
                    num_heads=num_heads,
                )
            ),
            slstm_block=sLSTMBlockConfig(
                slstm=sLSTMLayerConfig(
                    backend="vanilla",
                    num_heads=num_heads,
                    conv1d_kernel_size=4,
                    bias_init="powerlaw_blockdependent",
                ),
                feedforward=FeedForwardConfig(
                    proj_factor=1.3,
                    act_fn="gelu",
                ),
            ),
            context_length=context_length,
            num_blocks=num_blocks,
            embedding_dim=embedding_dim,
            slstm_at=[1],
        )

        self.xlstm = xLSTMBlockStack(cfg)

        self.wind_head = nn.Linear(
            embedding_dim, 1
        )

        self.physics_mlp = nn.Sequential(
            nn.Linear(physics_features, 32),
            nn.GELU(),
            nn.Linear(32, 16),
            nn.GELU(),
            nn.Linear(16, 1),
            nn.Sigmoid(),
        )

    def forward(self, x, physics):

        z = self.input_projection(x)
        h = self.xlstm(z)

        base_wind = F.softplus(
            self.wind_head(h)
        ).squeeze(-1)

        attenuation = self.physics_mlp(
            physics
        ).squeeze(-1)

        prediction = base_wind * attenuation

        return {
            "prediction": prediction,
            "base_wind": base_wind,
            "attenuation": attenuation,
        }
