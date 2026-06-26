import torch
import torch.nn as nn
import torch.nn.functional as F
from PhysNetModel import PhysNet
import cv2
import numpy as np

class AttentionPooling(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.attn = nn.Sequential(
            nn.Conv1d(dim, 1, kernel_size=1),
            nn.Softmax(dim=-1)
        )
    def forward(self, x):
        weights = self.attn(x)
        return (x * weights).sum(dim=-1)

class TemporalTransformer(nn.Module):
    def __init__(self, dim, nhead=4):
        super().__init__()
        self.encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d_model=dim, nhead=nhead, batch_first=True),
            num_layers=1
        )

    def forward(self, x):
        x = x.permute(0, 2, 1)
        return self.encoder(x).permute(0, 2, 1)

class OpticalFlowNoiseEstimator(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        B, C, T, H, W = x.shape
        noise_map = torch.zeros((B, T - 1), device=x.device)

        x = x.permute(0, 2, 1, 3, 4)

        for b in range(B):
            for t in range(T - 1):
                frame1 = x[b, t].cpu().numpy().transpose(1, 2, 0)  # [H, W, C]
                frame2 = x[b, t + 1].cpu().numpy().transpose(1, 2, 0)  # [H, W, C]
                gray1 = cv2.cvtColor((frame1 * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
                gray2 = cv2.cvtColor((frame2 * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)

                flow = cv2.calcOpticalFlowFarneback(
                    gray1, gray2,
                    None,
                    pyr_scale=0.5,
                    levels=3,
                    winsize=15,
                    iterations=3,
                    poly_n=5,
                    poly_sigma=1.2,
                    flags=0
                )
                mag = np.sqrt(flow[..., 0]**2 + flow[..., 1]**2)
                noise_val = np.std(mag)
                noise_map[b, t] = float(noise_val)

        noise_map = torch.cat([noise_map, noise_map[:, -1:]], dim=1)  # [B, T]
        return noise_map

class CrossViewAttention(nn.Module):
    def __init__(self, feat_dim):
        super().__init__()
        self.query = nn.Linear(feat_dim, feat_dim)
        self.key = nn.Linear(feat_dim, feat_dim)
        self.value = nn.Linear(feat_dim, feat_dim)

    def forward(self, feats):
        B, D, T = feats[0].shape
        stacked = torch.stack(feats, dim=1).mean(dim=-1)

        q = self.query(stacked)
        k = self.key(stacked)
        v = self.value(stacked)

        attn = F.softmax(torch.einsum('bid,bjd->bij', q, k) / (D ** 0.5), dim=-1)
        out = torch.einsum('bij,bjd->bid', attn, v)
        return out.mean(dim=1).unsqueeze(-1).expand(-1, -1, T)

class PatchDiscriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(1, 32, 7, 1, 3), nn.LeakyReLU(0.2),
            nn.Conv1d(32, 64, 7, 2, 3), nn.LeakyReLU(0.2),
            nn.Conv1d(64, 128, 7, 2, 3), nn.LeakyReLU(0.2),
            nn.Conv1d(128, 1, 3, 1, 1), nn.Sigmoid()
        )

    def forward(self, x):
        return self.net(x.unsqueeze(1))

class MultiViewPhysNetFusion(nn.Module):
    def __init__(self, pretrained_paths, in_ch=3, S=2, feat_dim=32):
        super().__init__()
        self.S, self.N, self.feat_dim = S, S*S+1, feat_dim
        self.deep_proj = nn.Conv1d(self.N, feat_dim, kernel_size=1)
        self.flow_estimator = OpticalFlowNoiseEstimator()
        # Add in __init__
        self.physnets_feat = nn.ModuleDict({v: self._load_physnet(p, freeze=False) for v, p in pretrained_paths.items()})
        self.physnets_deep = nn.ModuleDict({v: self._load_physnet(p, freeze=True) for v, p in pretrained_paths.items()})

        self.cross_attention = CrossViewAttention(feat_dim)
        self.temporal_fusion = TemporalTransformer(feat_dim)
        self.attn_pool = AttentionPooling(feat_dim)

        self.deep_weight_net = nn.Sequential(
            nn.Conv1d(self.N, 32, 1), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1), nn.Flatten(),
            nn.Linear(32, 1), nn.Sigmoid()
        )

        self.alpha = nn.Parameter(torch.tensor(0.5))
        self.proj = nn.Conv1d(feat_dim, self.N, kernel_size=1)
        self.discriminator = PatchDiscriminator()

    def _load_physnet(self, path, freeze=True):
        net = PhysNet(S=self.S, in_ch=3)
        state = torch.load(path, map_location='cpu')
        state = state.get('model', state)
        state = {k.replace('module.', ''): v for k, v in state.items()}
        net.load_state_dict(state)

        if freeze:
            for p in net.parameters():
                p.requires_grad = False
        else:
            for name, param in net.named_parameters():
                param.requires_grad = any(x in name for x in ['decoder1', 'decoder2', 'end'])
        return net

    def _compute_single_flow(self, x):
        return self.flow_estimator(x)

    def forward(self, x_left, x_center, x_right):
        B, C, T, H, W = x_left.shape
        noise_left = self._compute_single_flow(x_left)
        noise_center = self._compute_single_flow(x_center)
        noise_right = self._compute_single_flow(x_right)

        inv_noises = [1 / (n + 1e-6) for n in [noise_left, noise_center, noise_right]]
        sum_inv = sum(inv_noises)
        flow_weights = [
            torch.zeros_like(noise_left),
            torch.ones_like(noise_center),
            torch.zeros_like(noise_right)
        ]

        feats, deeps = [], []
        for name, x_view, w in zip(['left', 'center', 'right'], [x_left, x_center, x_right], flow_weights):
            feat, _ = self.physnets_feat[name](x_view)
            _, deep = self.physnets_deep[name](x_view)
            weight = self.deep_weight_net(deep).unsqueeze(-1) * w.unsqueeze(1)
            deeps.append(deep * weight)
            feats.append(feat*weight)

        fused_deep = torch.stack(deeps).sum(dim=0)
        fused_deep = self.deep_proj(fused_deep)

        shallow = self.cross_attention(feats)
        shallow = self.temporal_fusion(shallow)

        alpha = torch.sigmoid(self.alpha)
        fused = alpha * shallow + (1 - alpha) * fused_deep
        out = self.proj(fused)
        return out