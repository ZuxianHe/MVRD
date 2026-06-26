import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.fft


class PearsonLoss(nn.Module):
    def __init__(self, delta_t, K, Fs, high_pass=40, low_pass=250, eps: float = 1e-8, psd_weight=0.05):
        super().__init__()
        self.eps = eps
        self.psd_weight = psd_weight
        self.st_sampler = ST_sampling(delta_t, K, Fs, high_pass, low_pass)
        self.t_sampler = T_sampling(delta_t, K, Fs, high_pass, low_pass)
        self.mse = nn.MSELoss()

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        pred: [B, N, T] -> ST-rPPG block
        target: [B, T] -> ground truth signal
        """
        B, N, T = pred.shape
        pred_signal = pred[:, -1, :]
        pred_mean = pred_signal.mean(dim=1, keepdim=True)
        tgt_mean = target.mean(dim=1, keepdim=True)
        pred_c = pred_signal - pred_mean
        tgt_c = target - tgt_mean

        cov = torch.sum(pred_c * tgt_c, dim=1)
        var_pred = torch.sum(pred_c ** 2, dim=1)
        var_target = torch.sum(tgt_c ** 2, dim=1)
        rho = cov / (torch.sqrt(var_pred * var_target) + self.eps)
        loss_pearson = 1.0 - rho.mean()

        st_samples = self.st_sampler(pred)
        gt_samples = self.t_sampler(target, pred.shape)

        psd_loss = 0.
        count = 0
        for p_list, g_list in zip(st_samples, gt_samples):
            for p, g in zip(p_list, g_list):
                psd_loss += self.mse(p, g)
                count += 1
        psd_loss = psd_loss / count if count > 0 else torch.tensor(0.0, device=pred.device)

        return loss_pearson + self.psd_weight * psd_loss

class AdversarialLoss(nn.Module):
    def __init__(self, gan_mode='vanilla'):
        super().__init__()
        self.loss_fn = nn.BCELoss() if gan_mode == 'vanilla' else nn.MSELoss()

    def forward(self, discriminator, pred_sig):
        pred_prob = discriminator(pred_sig)
        valid = torch.ones_like(pred_prob)
        gan_loss = self.loss_fn(pred_prob, valid)
        return gan_loss

class CalculateNormPSD(nn.Module):
    def __init__(self, Fs, high_pass, low_pass):
        super().__init__()
        self.Fs = Fs
        self.high_pass = high_pass
        self.low_pass = low_pass

    def forward(self, x, zero_pad=0):
        x = x - torch.mean(x, dim=-1, keepdim=True)
        if zero_pad > 0:
            L = x.shape[-1]
            x = F.pad(x, (int(zero_pad / 2 * L), int(zero_pad / 2 * L)), 'constant', 0)

        x = torch.view_as_real(torch.fft.rfft(x, dim=-1, norm='forward'))
        x = x[..., 0]**2 + x[..., 1]**2

        Fn = self.Fs / 2
        freqs = torch.linspace(0, Fn, x.shape[-1], device=x.device)
        mask = (freqs >= self.high_pass / 60) & (freqs <= self.low_pass / 60)
        x = x[..., mask]
        x = x / (x.sum(dim=-1, keepdim=True) + 1e-8)
        return x

class ST_sampling(nn.Module):
    def __init__(self, delta_t, K, Fs, high_pass, low_pass):
        super().__init__()
        self.delta_t = delta_t
        self.K = K
        self.norm_psd = CalculateNormPSD(Fs, high_pass, low_pass)

    def forward(self, input):  # [B, N, T]
        samples = []
        for b in range(input.shape[0]):
            video_samples = []
            for n in range(input.shape[1]):
                for i in range(self.K):
                    offset = torch.randint(0, input.shape[-1] - self.delta_t + 1, (1,), device=input.device)
                    psd = self.norm_psd(input[b, n, offset:offset + self.delta_t].unsqueeze(0)).squeeze(0)
                    video_samples.append(psd)
            samples.append(video_samples)
        return samples

class T_sampling(nn.Module):
    def __init__(self, delta_t, K, Fs, high_pass, low_pass):
        super().__init__()
        self.delta_t = delta_t
        self.K = K
        self.norm_psd = CalculateNormPSD(Fs, high_pass, low_pass)

    def forward(self, input, ST_shape):  # input: [B, T]
        samples = []
        for b in range(input.shape[0]):
            sig_samples = []
            for n in range(ST_shape[1]):
                for i in range(self.K):
                    offset = torch.randint(0, input.shape[-1] - self.delta_t + 1, (1,), device=input.device)
                    psd = self.norm_psd(input[b, offset:offset + self.delta_t].unsqueeze(0)).squeeze(0)
                    sig_samples.append(psd)
            samples.append(sig_samples)
        return samples
