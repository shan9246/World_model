import torch.nn as nn
import torch
import torch.nn as nn
import torch.nn.functional as F

class ImageDecoder(nn.Module):
    def __init__(self, latent_dim=512):
        super().__init__()

        self.fc = nn.Linear(latent_dim, 256 * 7 * 7)

        self.net = nn.Sequential(
            nn.ConvTranspose2d(256, 128, 4, 2, 1),
            nn.ReLU(),
            nn.ConvTranspose2d(128, 64, 4, 2, 1),
            nn.ReLU(),
            nn.ConvTranspose2d(64, 32, 4, 2, 1),
            nn.ReLU(),
            nn.ConvTranspose2d(32, 16, 4, 2, 1),
            nn.ReLU(),
            nn.ConvTranspose2d(16, 1, 4, 2, 1),
            nn.Tanh()
        )

    def forward(self, z):
        x = self.fc(z)
        x = x.view(-1, 256, 7, 7)
        return self.net(x)
class ImageDecoder_2(nn.Module):
    """
    Improved JEPA Image Decoder
    Latent : [B, 512]
    Output : [B, 1, H, W]
    """
    def __init__(self, latent_dim=512):
        super().__init__()

        self.fc = nn.Sequential(
            nn.Linear(latent_dim, 512 * 7 * 7),
            nn.LeakyReLU(0.2, inplace=True)
        )

        self.net = nn.Sequential(
            nn.ConvTranspose2d(512, 256, 4, 2, 1),  # 7 -> 14
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2, inplace=True),

            nn.ConvTranspose2d(256, 128, 4, 2, 1),  # 14 -> 28
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),

            nn.ConvTranspose2d(128, 64, 4, 2, 1),   # 28 -> 56
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.2, inplace=True),

            nn.ConvTranspose2d(64, 32, 4, 2, 1),    # 56 -> 112
            nn.BatchNorm2d(32),
            nn.LeakyReLU(0.2, inplace=True),

            nn.ConvTranspose2d(32, 16, 4, 2, 1),    # 112 -> 224
            nn.BatchNorm2d(16),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(16, 1, kernel_size=3, padding=1),
            nn.Tanh()
        )

    def forward(self, z):
        x = self.fc(z)
        x = x.view(z.size(0), 512, 7, 7)
        return self.net(x)

    
# diffusion_decoder.py

# =========================================================
# DIFFUSION SCHEDULE
# =========================================================
class DiffusionSchedule:
    def __init__(self, T=1000, beta_start=1e-4, beta_end=0.02):
        self.T = T
        self.beta = torch.linspace(beta_start, beta_end, T)
        self.alpha = 1.0 - self.beta
        self.alpha_bar = torch.cumprod(self.alpha, dim=0)

    def to(self, device):
        self.beta = self.beta.to(device)
        self.alpha = self.alpha.to(device)
        self.alpha_bar = self.alpha_bar.to(device)
        return self


# =========================================================
# FiLM CONDITIONING
# =========================================================
class FiLM(nn.Module):
    def __init__(self, cond_dim, feat_dim):
        super().__init__()
        self.mlp = nn.Linear(cond_dim, feat_dim * 2)

    def forward(self, x, cond):
        gamma, beta = self.mlp(cond).chunk(2, dim=1)
        gamma = gamma[:, :, None, None]
        beta  = beta[:, :, None, None]
        return gamma * x + beta


# =========================================================
# CONDITIONAL DIFFUSION U-NET
# =========================================================
class DiffusionUNet(nn.Module):
    def __init__(self, cond_dim=256):
        super().__init__()

        self.conv1 = nn.Conv2d(1, 64, 3, padding=1)
        self.conv2 = nn.Conv2d(64, 128, 3, padding=1)
        self.conv3 = nn.Conv2d(128, 128, 3, padding=1)
        self.conv4 = nn.Conv2d(128, 64, 3, padding=1)
        self.conv5 = nn.Conv2d(64, 1, 3, padding=1)

        self.film1 = FiLM(cond_dim, 64)
        self.film2 = FiLM(cond_dim, 128)
        self.film3 = FiLM(cond_dim, 128)
        self.film4 = FiLM(cond_dim, 64)

    def forward(self, x, cond):
        x = F.relu(self.film1(self.conv1(x), cond))
        x = F.relu(self.film2(self.conv2(x), cond))
        x = F.relu(self.film3(self.conv3(x), cond))
        x = F.relu(self.film4(self.conv4(x), cond))
        return self.conv5(x)


# =========================================================
# DIFFUSION UTILITIES
# =========================================================
def q_sample(x0, t, schedule, noise=None):
    if noise is None:
        noise = torch.randn_like(x0)

    alpha_bar = schedule.alpha_bar[t][:, None, None, None]
    return torch.sqrt(alpha_bar) * x0 + torch.sqrt(1 - alpha_bar) * noise


def diffusion_loss(model, schedule, x0, cond):
    B = x0.size(0)
    t = torch.randint(0, schedule.T, (B,), device=x0.device)

    noise = torch.randn_like(x0)
    x_t = q_sample(x0, t, schedule, noise)

    noise_pred = model(x_t, cond)
    return F.mse_loss(noise_pred, noise)


@torch.no_grad()
def sample_diffusion(model, schedule, cond, shape):
    x = torch.randn(shape, device=cond.device)

    for t in reversed(range(schedule.T)):
        beta = schedule.beta[t]
        alpha = schedule.alpha[t]
        alpha_bar = schedule.alpha_bar[t]

        noise_pred = model(x, cond)
        noise = torch.randn_like(x) if t > 0 else 0

        x = (
            1 / torch.sqrt(alpha) *
            (x - beta / torch.sqrt(1 - alpha_bar) * noise_pred)
            + torch.sqrt(beta) * noise
        )

    return x
