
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


# ============================================================
# SPATIAL CNN ENCODER
# ============================================================

class SpatialEncoder(nn.Module):

    def __init__(self, input_features, embedding_dim=64):

        super().__init__()

        self.encoder = nn.Sequential(

            # Input: (B*T, F+P, 50, 80)
            nn.Conv2d(
                input_features,
                32,
                kernel_size=3,
                padding=1
            ),
            nn.BatchNorm2d(32),
            nn.GELU(),

            # Downsample: 50x80 -> 25x40
            nn.Conv2d(
                32,
                64,
                kernel_size=3,
                stride=2,
                padding=1
            ),
            nn.BatchNorm2d(64),
            nn.GELU(),

            nn.Conv2d(
                64,
                embedding_dim,
                kernel_size=3,
                padding=1
            ),
            nn.BatchNorm2d(embedding_dim),
            nn.GELU(),
        )

    def forward(self, x):

        return self.encoder(x)


# ============================================================
# TEMPORAL xLSTM
# ============================================================

class TemporalxLSTM(nn.Module):

    def __init__(
        self,
        embedding_dim=64,
        num_blocks=2,
        num_heads=4,
        context_length=12,
    ):

        super().__init__()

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

            # Use sLSTM in the second block.
            slstm_at=[1],
        )

        self.xlstm = xLSTMBlockStack(cfg)

        # Learn which months are more important
        # for predicting the annual TC distribution.
        self.temporal_attention = nn.Linear(
            embedding_dim,
            1
        )

    def forward(self, x):
        """
        Input:
            x: (B, T, D)

        Output:
            (B, D)
        """

        h = self.xlstm(x)

        # Temporal attention.
        attention_scores = self.temporal_attention(
            h
        ).squeeze(-1)

        attention_weights = torch.softmax(
            attention_scores,
            dim=1
        )

        # Weighted temporal aggregation.
        output = torch.sum(
            h * attention_weights.unsqueeze(-1),
            dim=1
        )

        return output


# ============================================================
# SPATIAL CNN DECODER
# ============================================================

class SpatialDecoder(nn.Module):

    def __init__(
        self,
        embedding_dim=64,
        physics_features=6,
        output_channels=2,
    ):

        super().__init__()

        self.decoder = nn.Sequential(

            nn.Conv2d(
                embedding_dim + physics_features,
                64,
                kernel_size=3,
                padding=1
            ),
            nn.BatchNorm2d(64),
            nn.GELU(),

            nn.Conv2d(
                64,
                32,
                kernel_size=3,
                padding=1
            ),
            nn.BatchNorm2d(32),
            nn.GELU(),

            nn.Conv2d(
                32,
                output_channels,
                kernel_size=1
            ),
        )

    def forward(self, x, physics):

        # x:       (B, D, 25, 40)
        # physics: (B, P, 50, 80)

        x = F.interpolate(
            x,
            size=(50, 80),
            mode="bilinear",
            align_corners=False
        )

        # Include static physical information
        # in the final spatial prediction.
        x = torch.cat(
            [x, physics],
            dim=1
        )

        return self.decoder(x)


# ============================================================
# PHYSICS-INFORMED CNN-xLSTM MODEL
# ============================================================

class PhysicsInformedCNNxLSTM(nn.Module):

    def __init__(
        self,
        input_features,
        physics_features=6,
        embedding_dim=64,
        num_blocks=2,
        num_heads=4,
        context_length=12,
        grid_height=50,
        grid_width=80,
    ):

        super().__init__()

        self.input_features = input_features
        self.physics_features = physics_features

        self.embedding_dim = embedding_dim

        self.grid_height = grid_height
        self.grid_width = grid_width

        self.context_length = context_length

        # ----------------------------------------------------
        # 1. Spatial CNN encoder
        # ----------------------------------------------------

        self.spatial_encoder = SpatialEncoder(
            input_features=input_features + physics_features,
            embedding_dim=embedding_dim
        )

        # ----------------------------------------------------
        # 2. Temporal xLSTM
        # ----------------------------------------------------

        self.temporal_xlstm = TemporalxLSTM(
            embedding_dim=embedding_dim,
            num_blocks=num_blocks,
            num_heads=num_heads,
            context_length=context_length
        )

        # ----------------------------------------------------
        # 3. Spatial CNN decoder
        # ----------------------------------------------------

        self.spatial_decoder = SpatialDecoder(
            embedding_dim=embedding_dim,
            physics_features=physics_features,
            output_channels=2
        )

    def forward(self, x, physics):

        """
        Parameters
        ----------
        x:
            Monthly ERA5 input.

            Shape:
                (B, 12, 50, 80, F)

        physics:
            Static physical variables.

            Shape:
                (B, P, 50, 80)

        Returns
        -------
        Dictionary:
            predicted_count:
                (B, 50, 80)

            predicted_intensity:
                (B, 50, 80)
        """

        B, T, H, W, F_in = x.shape

        # ----------------------------------------------------
        # 1. Input validation
        # ----------------------------------------------------

        if T != self.context_length:
            raise ValueError(
                f"Expected {self.context_length} months, "
                f"but received {T}."
            )

        if H != self.grid_height or W != self.grid_width:
            raise ValueError(
                f"Expected spatial dimensions "
                f"{self.grid_height}x{self.grid_width}, "
                f"but received {H}x{W}."
            )

        if F_in != self.input_features:
            raise ValueError(
                f"Expected {self.input_features} ERA5 features, "
                f"but received {F_in}."
            )

        if physics.shape != (
            B,
            self.physics_features,
            H,
            W
        ):
            raise ValueError(
                "Physics input must have shape "
                f"(B, {self.physics_features}, {H}, {W})."
            )

        # ----------------------------------------------------
        # 2. Rearrange ERA5 input
        # ----------------------------------------------------

        # Original:
        # (B, T, H, W, F)

        # Convert to:
        # (B, T, F, H, W)

        x = x.permute(
            0, 1, 4, 2, 3
        ).contiguous()

        # ----------------------------------------------------
        # 3. Add static physics features
        # ----------------------------------------------------

        # Physics:
        # (B, P, H, W)

        # Repeat across monthly input.
        physics_monthly = physics.unsqueeze(1).expand(
            -1,
            T,
            -1,
            -1,
            -1
        )

        # Combined:
        # (B, T, F+P, H, W)

        x = torch.cat(
            [x, physics_monthly],
            dim=2
        )

        # ----------------------------------------------------
        # 4. Spatial CNN encoding
        # ----------------------------------------------------

        # Merge batch and time for shared CNN processing.

        x = x.reshape(
            B * T,
            self.input_features + self.physics_features,
            H,
            W
        )

        spatial_features = self.spatial_encoder(x)

        # Output:
        # (B*T, D, 25, 40)

        _, D, H_small, W_small = spatial_features.shape

        # Restore temporal dimension.
        spatial_features = spatial_features.reshape(
            B,
            T,
            D,
            H_small,
            W_small
        )

        # ----------------------------------------------------
        # 5. Temporal xLSTM at every spatial location
        # ----------------------------------------------------

        # Original:
        # (B, T, D, H_small, W_small)

        # Rearrange:
        # (B, H_small, W_small, T, D)

        temporal_input = spatial_features.permute(
            0, 3, 4, 1, 2
        ).contiguous()

        # Each grid location becomes one temporal sequence.
        #
        # Number of sequences:
        # B * 25 * 40

        temporal_input = temporal_input.reshape(
            B * H_small * W_small,
            T,
            D
        )

        # xLSTM processes 12 months at each location.
        temporal_output = self.temporal_xlstm(
            temporal_input
        )

        # Output:
        # (B * 25 * 40, D)

        # ----------------------------------------------------
        # 6. Restore spatial representation
        # ----------------------------------------------------

        spatial_output = temporal_output.reshape(
            B,
            H_small,
            W_small,
            D
        )

        spatial_output = spatial_output.permute(
            0, 3, 1, 2
        ).contiguous()

        # Shape:
        # (B, D, 25, 40)

        # ----------------------------------------------------
        # 7. Spatial CNN decoder
        # ----------------------------------------------------

        raw_output = self.spatial_decoder(
            spatial_output,
            physics
        )

        # Shape:
        # (B, 2, 50, 80)

        # ----------------------------------------------------
        # 8. Separate output channels
        # ----------------------------------------------------

        # Channel 1:
        # Expected annual number of post-landfall storms.

        predicted_count = F.softplus(
            raw_output[:, 0]
        )

        # Channel 2:
        # Mean wind intensity conditional on occurrence.

        predicted_intensity = F.softplus(
            raw_output[:, 1]
        )

        return {
            "predicted_count": predicted_count,
            "predicted_intensity": predicted_intensity,
        }


# ============================================================
# ANNUAL TC DISTRIBUTION LOSS
# ============================================================

def annual_distribution_loss(
    outputs,
    tc_count,
    wind_mean,
    land_mask,
    count_weight=1.0,
    intensity_weight=1.0,
):
    """
    Parameters
    ----------
    outputs:
        Model output dictionary.

    tc_count:
        Annual number of distinct storms per grid cell.
        Shape: (B, 50, 80)

    wind_mean:
        Annual mean post-landfall intensity.
        Shape: (B, 50, 80)

        Cells without TC observations should contain NaN.

    land_mask:
        Boolean land mask.
        Shape: (B, 50, 80)

        True = land cell
        False = ocean cell

    Returns
    -------
    total_loss, loss_components
    """

    predicted_count = outputs["predicted_count"]
    predicted_intensity = outputs["predicted_intensity"]

    # --------------------------------------------------------
    # 1. Prepare targets
    # --------------------------------------------------------

    tc_count = torch.nan_to_num(
        tc_count,
        nan=0.0
    )

    # Restrict occurrence/count loss to land.
    valid_land = land_mask.bool()

    # --------------------------------------------------------
    # 2. Count loss
    # --------------------------------------------------------

    count_loss_map = F.poisson_nll_loss(
        predicted_count,
        tc_count,
        log_input=False,
        full=False,
        reduction="none"
    )

    count_loss = (
        count_loss_map * valid_land.float()
    ).sum() / valid_land.float().sum().clamp_min(1.0)

    # --------------------------------------------------------
    # 3. Intensity loss
    # --------------------------------------------------------

    # Only cells containing post-landfall TC observations
    # should contribute to intensity loss.

    valid_intensity = (
        valid_land
        & (tc_count > 0)
        & torch.isfinite(wind_mean)
    )

    safe_wind_mean = torch.nan_to_num(
        wind_mean,
        nan=0.0,
        posinf=0.0,
        neginf=0.0
    )

    intensity_loss_map = F.smooth_l1_loss(
        predicted_intensity,
        safe_wind_mean,
        reduction="none"
    )

    intensity_loss = (
        intensity_loss_map * valid_intensity.float()
    ).sum() / valid_intensity.float().sum().clamp_min(1.0)

    # --------------------------------------------------------
    # 4. Total loss
    # --------------------------------------------------------

    total_loss = (
        count_weight * count_loss
        + intensity_weight * intensity_loss
    )

    return total_loss, {
        "count_loss": count_loss.detach(),
        "intensity_loss": intensity_loss.detach(),
        "total_loss": total_loss.detach(),
    }


# ============================================================
# MODEL TEST
# ============================================================

if __name__ == "__main__":

    DEVICE = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Device:", DEVICE)

    # Example configuration.
    INPUT_FEATURES = 8
    PHYSICS_FEATURES = 6

    model = PhysicsInformedCNNxLSTM(
        input_features=INPUT_FEATURES,
        physics_features=PHYSICS_FEATURES,
        embedding_dim=64,
        num_blocks=2,
        num_heads=4,
        context_length=12,
    ).to(DEVICE)

    # Example input:
    # One year represented by 12 monthly ERA5 maps.

    x = torch.randn(
        1,
        12,
        50,
        80,
        INPUT_FEATURES
    ).to(DEVICE)

    # Static physical variables.
    physics = torch.randn(
        1,
        PHYSICS_FEATURES,
        50,
        80
    ).to(DEVICE)

    # Example target.
    tc_count = torch.randint(
        0, 3,
        (1, 50, 80)
    ).float().to(DEVICE)

    wind_mean = torch.rand(
        1, 50, 80
    ).to(DEVICE) * 40.0

    # Simulate no-TC cells.
    wind_mean[tc_count == 0] = float("nan")

    land_mask = torch.ones(
        1, 50, 80,
        dtype=torch.bool
    ).to(DEVICE)

    # Forward pass.
    model.eval()

    with torch.no_grad():

        outputs = model(
            x,
            physics
        )

    print("\nModel output shapes:")

    for name, value in outputs.items():
        print(name, value.shape)

    # Test loss.
    loss, components = annual_distribution_loss(
        outputs,
        tc_count,
        wind_mean,
        land_mask
    )

    print("\nLoss components:")

    for name, value in components.items():
        print(name, value.item())

    print("\nTotal parameters:")

    total_parameters = sum(
        p.numel() for p in model.parameters()
    )

    print(f"{total_parameters:,}")

    print("\nModel test completed.")

