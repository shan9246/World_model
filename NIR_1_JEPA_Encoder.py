import torch
import torch.nn as nn

# ==================================================
# CNN ENCODER (shared backbone)
# ==================================================
class CNNEncoder(nn.Module):
    def __init__(self, latent_dim=256):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3, stride=2, padding=1),   # 224 → 112
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),

            nn.Conv2d(32, 64, 3, stride=2, padding=1),  # 112 → 56
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),

            nn.Conv2d(64, 128, 3, stride=2, padding=1), # 56 → 28
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),

            nn.Conv2d(128, 256, 3, stride=2, padding=1),# 28 → 14
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),

            nn.AdaptiveAvgPool2d(1)                     # [B,256,1,1]
        )

        self.projection = nn.Linear(256, latent_dim)

    def forward(self, x):
        x = self.features(x)
        x = x.flatten(1)
        z = self.projection(x)
        return z


# ==================================================
# JEPA PREDICTOR (latent → latent)
# ==================================================
class JEPAPredictor(nn.Module):
    def __init__(self, latent_dim=256):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(latent_dim, latent_dim),
            nn.LayerNorm(latent_dim),
            nn.ReLU(inplace=True),
            nn.Linear(latent_dim, latent_dim)
        )

    def forward(self, z):
        return self.net(z)


# ==================================================
# JEPA WORLD MODEL
# ==================================================
class JEPAWorldModel(nn.Module):
    def __init__(self, latent_dim=256):
        super().__init__()

        self.context_encoder = CNNEncoder(latent_dim)
        self.target_encoder  = CNNEncoder(latent_dim)
        self.predictor = JEPAPredictor(latent_dim)

        # Target encoder is frozen (JEPA rule)
        for p in self.target_encoder.parameters():
            p.requires_grad = False

    def forward(self, img1, img2):
        z1 = self.context_encoder(img1)
        z2_hat = self.predictor(z1)

        with torch.no_grad():
            z2 = self.target_encoder(img2)

        return z2_hat, z2

    
    
    
    
# world_model_jepa.py
import torch
import torch.nn as nn
import torch.nn.functional as F

# =========================================================
# IMAGE ENCODER (fθ / fθ′)
# =========================================================
class ImageEncoder_1(nn.Module):
    """
    Input : [B, 1, H, W]
    Output: [B, C, H', W']
    """
    def __init__(self, out_dim=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 32, 4, 2, 1),
            nn.BatchNorm2d(32),
            nn.ReLU(),

            nn.Conv2d(32, 64, 4, 2, 1),
            nn.BatchNorm2d(64),
            nn.ReLU(),

            nn.Conv2d(64, 128, 4, 2, 1),
            nn.BatchNorm2d(128),
            nn.ReLU(),

            nn.Conv2d(128, out_dim, 3, 1, 1),
        )

    def forward(self, x):
        return self.net(x)


# =========================================================
# MOTION ENCODER (Aψ)
# =========================================================
class MotionEncoder(nn.Module):
    """
    Input : [B, 6]  (Δx, Δy, Δz, Δroll, Δpitch, Δyaw)
    Output: [B, C]
    """
    def __init__(self, embed_dim=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(6, 128),
            nn.ReLU(),
            nn.Linear(128, embed_dim)
        )

    def forward(self, delta_pose):
        return self.net(delta_pose)


# =========================================================
# JEPA PREDICTOR (gϕ)
# =========================================================
class JEPAPredictor(nn.Module):
    """
    Motion-conditioned transformer
    """
    def __init__(self, embed_dim=256, num_layers=4, num_heads=4):
        super().__init__()

        layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers)
        self.proj = nn.Linear(embed_dim, embed_dim)

    def forward(self, feat_map, motion_emb):
        B, C, H, W = feat_map.shape

        tokens = feat_map.flatten(2).transpose(1, 2)   # [B, HW, C]
        motion_token = motion_emb.unsqueeze(1)         # [B, 1, C]

        x = torch.cat([motion_token, tokens], dim=1)
        x = self.transformer(x)

        return self.proj(x[:, 0])  # motion token output


# =========================================================
# EMA UPDATE (Target Encoder)
# =========================================================
@torch.no_grad()
def update_ema(encoder, ema_encoder, momentum=0.996):
    for p, p_ema in zip(encoder.parameters(), ema_encoder.parameters()):
        p_ema.data.mul_(momentum).add_(p.data * (1.0 - momentum))


# =========================================================
# JEPA FORWARD (Phase-1)
# =========================================================
def jepa_forward(
    img_t, img_t1, delta_pose,
    ctx_encoder, tgt_encoder,
    motion_encoder, predictor
):
    """
    Returns:
        h_pred : predicted latent for I_{t+1}
        h_gt   : target latent (EMA encoder)
    """
    h_t = ctx_encoder(img_t)
    z_motion = motion_encoder(delta_pose)
    h_pred = predictor(h_t, z_motion)

    with torch.no_grad():
        h_gt = tgt_encoder(img_t1).mean(dim=[2, 3])  # AvgPool

    return h_pred, h_gt


class Fire(nn.Module):
    """
    SqueezeNet Fire block
    """
    def __init__(self, in_channels, squeeze_channels, expand_channels):
        super().__init__()

        self.squeeze = nn.Conv2d(in_channels, squeeze_channels, kernel_size=1)

        self.expand1x1 = nn.Conv2d(
            squeeze_channels, expand_channels, kernel_size=1
        )
        self.expand3x3 = nn.Conv2d(
            squeeze_channels, expand_channels, kernel_size=3, padding=1
        )

        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.relu(self.squeeze(x))
        return torch.cat(
            [
                self.relu(self.expand1x1(x)),
                self.relu(self.expand3x3(x)),
            ],
            dim=1
        )
class ImageEncoder_2(nn.Module):
    """
    Input : [B, 1, H, W]
    Output: [B, 512, H', W']
    """
    def __init__(self, out_dim=512):
        super().__init__()

        # Stem
        self.stem = nn.Sequential(
            nn.Conv2d(1, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True)
        )

        # Fire blocks
        self.fire2 = Fire(64, 16, 64)     # -> 128
        self.fire3 = Fire(128, 16, 64)    # -> 128
        self.pool3 = nn.MaxPool2d(2, 2)

        self.fire4 = Fire(128, 32, 128)   # -> 256
        self.fire5 = Fire(256, 32, 128)   # -> 256
        self.pool5 = nn.MaxPool2d(2, 2)

        self.fire6 = Fire(256, 48, 192)   # -> 384
        self.fire7 = Fire(384, 48, 192)   # -> 384

        # Projection to JEPA latent dim
        self.proj = nn.Conv2d(384, out_dim, kernel_size=1)

    def forward(self, x):
        x = self.stem(x)

        x = self.fire2(x)
        x = self.fire3(x)
        x = self.pool3(x)

        x = self.fire4(x)
        x = self.fire5(x)
        x = self.pool5(x)

        x = self.fire6(x)
        x = self.fire7(x)

        x = self.proj(x)  # [B, 512, H', W']
        return x
class MotionEncoder_2(nn.Module):
    """
    Input : [B, 6]  (Δx, Δy, Δz, Δroll, Δpitch, Δyaw)
    Output: [B, 512]
    """
    def __init__(self, embed_dim=512):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(6, 128),
            nn.ReLU(),
            nn.Linear(128, embed_dim)
        )

    def forward(self, delta_pose):
        return self.net(delta_pose)
class JEPAPredictor_2(nn.Module):
    """
    Motion-conditioned transformer predictor
    """
    def __init__(self, embed_dim=512, num_layers=4, num_heads=8):
        super().__init__()

        layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            batch_first=True
        )

        self.transformer = nn.TransformerEncoder(layer, num_layers)
        self.proj = nn.Linear(embed_dim, embed_dim)

    def forward(self, feat_map, motion_emb):
        """
        feat_map : [B, 512, H, W]
        motion_emb : [B, 512]
        """
        B, C, H, W = feat_map.shape

        tokens = feat_map.flatten(2).transpose(1, 2)  # [B, HW, 512]
        motion_token = motion_emb.unsqueeze(1)        # [B, 1, 512]

        x = torch.cat([motion_token, tokens], dim=1) # [B, HW+1, 512]
        x = self.transformer(x)

        return self.proj(x[:, 0])  # motion token output
@torch.no_grad()
def update_ema_2(encoder, ema_encoder, momentum=0.996):
    for p, p_ema in zip(encoder.parameters(), ema_encoder.parameters()):
        p_ema.data.mul_(momentum).add_(p.data * (1.0 - momentum))
class JEPAWorldModel_2(nn.Module):
    """
    JEPA World Model (Phase-1, 512-dim, SqueezeNet backbone)
    """
    def __init__(self, latent_dim=512):
        super().__init__()

        self.context_encoder = ImageEncoder_2(latent_dim)
        self.target_encoder  = ImageEncoder_2(latent_dim)
        self.motion_encoder  = MotionEncoder_2(latent_dim)
        self.predictor       = JEPAPredictor_2(latent_dim)

        # ---- EMA target encoder ----
        self.target_encoder.load_state_dict(
            self.context_encoder.state_dict()
        )
        for p in self.target_encoder.parameters():
            p.requires_grad = False

    def forward(self, img1, img2, delta_pose):
        """
        img1 : I_t
        img2 : I_{t+1}
        delta_pose : motion (6D)

        Returns:
            z2_hat : predicted latent
            z2     : target latent (EMA)
        """
        h_t = self.context_encoder(img1)              # [B, 512, H', W']
        z_m = self.motion_encoder(delta_pose)         # [B, 512]

        z2_hat = self.predictor(h_t, z_m)             # [B, 512]

        with torch.no_grad():
            z2 = self.target_encoder(img2).mean(dim=[2, 3])

        return z2_hat, z2
