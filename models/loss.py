import torch
import numpy as np
import torch.nn.functional as F
from torch import nn

class SiLogLoss(nn.Module):
    def __init__(self, args, lambd=0.5):
        super().__init__()
        self.min_depth = args.min_depth
        self.max_depth = args.max_depth
        self.USE_DEPTHGT = args.USE_DEPTHGT
        self.lambd = lambd

    def forward(self, pred, target):
        if self.USE_DEPTHGT:
            mask = (self.min_depth <= pred) & (pred < self.max_depth) & (self.min_depth <= target) & (target < self.max_depth)
        else:
            mask = (pred > 0) & (target > 0)
        diff_log = torch.log(target[mask]) - torch.log(pred[mask])
        loss = torch.sqrt(torch.pow(diff_log, 2).mean() - self.lambd * torch.pow(diff_log.mean(), 2))
        return loss
    
class SSiLoss(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, pred, target):
        B = pred.shape[0]
        pred_flat = pred.view(B, -1)
        target_flat = target.view(B, -1)

        pred_norm = (pred_flat - pred_flat.min()) / (pred_flat.max() - pred_flat.min())
        target_norm = (target_flat - target_flat.min()) / (target_flat.max() - target_flat.min())

        pred_median = pred_norm.median(dim=1, keepdim=True)[0]
        target_median = target_norm.median(dim=1, keepdim=True)[0]

        pred_centered = pred_flat - pred_median
        target_centered = target_flat - target_median

        pred_ssi = pred_centered / torch.abs(pred_centered).mean(dim=1, keepdim=True)
        target_ssi = target_centered / torch.abs(target_centered).mean(dim=1, keepdim=True)

        return torch.abs(pred_ssi - target_ssi).mean()

class LabelLoss(nn.Module):
    def __init__(self, args, loss_type="silog"):
        super().__init__()
        if loss_type == "l1":
            self.loss_func = F.l1_loss
        elif loss_type == "silog":
            self.loss_func = SiLogLoss(args)
        elif loss_type == "ssi":
            self.loss_func = SSiLoss()

    def forward(self, pred, target):
        return self.loss_func(pred, target)
    
class GradientLoss(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, pred, target):
        pred_dx = pred[:, :, 1:] - pred[:, :, :-1]
        target_dx = target[:, :, 1:] - target[:, :, :-1]

        pred_dy = pred[:, 1:, :] - pred[:, :-1, :]
        target_dy = target[:, 1:, :] - target[:, :-1, :]

        loss_x = F.l1_loss(pred_dx, target_dx)
        loss_y = F.l1_loss(pred_dy, target_dy)

        return loss_x + loss_y

class SpatialLoss(nn.Module):
    def __init__(self, tau=0.1):
        super().__init__()
        self.tau = tau

    def forward(self, patch_h, patch_w, feature, image_feature, event_feature, masks):
        B, _, _ = feature.shape
        W = F.interpolate(masks.unsqueeze(1), size=(patch_h, patch_w), mode='bicubic').squeeze(1).view(B, -1)

        sim_fu_e = torch.exp(F.cosine_similarity(feature, event_feature, dim=2) / self.tau)
        sim_fu_i = torch.exp(F.cosine_similarity(feature, image_feature, dim=2) / self.tau)
        Z = sim_fu_e + sim_fu_i
        L = -W * torch.log(sim_fu_e / Z) - (1 - W) * torch.log(sim_fu_i / Z)

        return L.mean()

class TemporalLoss(nn.Module):
    def __init__(self, sample_num=10, sample_size=(5, 5), tau=1.0):
        super().__init__()
        self.sample_num = sample_num
        self.sample_size = sample_size
        self.tau = tau

    def SupConLoss(self, feat, maskt_f, maskt_h):
        B, H, W, D = feat.shape
        feat = feat.contiguous().view(B, H * W, D)

        label_map = torch.full_like(maskt_f, -1, dtype=torch.long)
        label_map[maskt_f > 0] = 1
        label_map[maskt_h > 0] = 0

        feat  = F.normalize(feat, dim=2)
        feat  = feat.view(-1, D)
        label = label_map.contiguous().view(-1)

        valid = label >= 0
        feat  = feat[valid]
        label = label[valid]

        if feat.size(0) < 2: return feat.new_tensor(0.0)
        
        sim = torch.matmul(feat, feat.T) / self.tau
        self_mask = torch.eye(sim.size(0), dtype=torch.bool, device=sim.device)
        sim.masked_fill_(self_mask, -1e9)

        pos_mask = label.unsqueeze(0) == label.unsqueeze(1) 
        pos_mask &= ~self_mask

        log_prob = F.log_softmax(sim, dim=1)
        mean_log_prob_pos = (log_prob * pos_mask).sum(1) / pos_mask.sum(1).clamp_min(1)

        loss = -mean_log_prob_pos.mean()
        return loss

    def forward(self, patch_h, patch_w, feature, maskt_future, maskt_history):
        B, _, D = feature.shape
        feature_map = feature.view(B, patch_h, patch_w, D)
        maskt_f = F.interpolate(maskt_future.unsqueeze(1), size=(patch_h, patch_w), mode='nearest').squeeze(1)
        maskt_h = F.interpolate(maskt_history.unsqueeze(1), size=(patch_h, patch_w), mode='nearest').squeeze(1)

        total_loss = torch.tensor([0.0]).to(feature.device)
        for i in range(self.sample_num):
            h_start = np.random.randint(0, patch_h - self.sample_size[0] + 1)
            w_start = np.random.randint(0, patch_w - self.sample_size[1] + 1)
            h_end = h_start + self.sample_size[0]
            w_end = w_start + self.sample_size[1]

            feature_map_sample = feature_map[:, h_start:h_end, w_start:w_end, :]
            maskt_f_sample = maskt_f[:, h_start:h_end, w_start:w_end]
            maskt_h_sample = maskt_h[:, h_start:h_end, w_start:w_end]

            total_loss += self.SupConLoss(feature_map_sample, maskt_f_sample, maskt_h_sample)

        return total_loss / self.sample_num