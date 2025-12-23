import torch

class Metrics:
    def __init__(self, min_d=0.1):
        self.min_d = min_d
        self.metrics_dict = {
            "delta_acc1": [],
            "delta_acc2": [],
            "delta_acc3": [],
            "absrel_error": [],
            "grad_error": []
        }

    def delta_acc1(self, pred, target, mask=None):
        mask = (pred > self.min_d) & (target > self.min_d) if mask is None else mask

        pred = pred[mask]
        target = target[mask]
        ratio = torch.max(pred / target, target / pred)

        delta = (ratio < 1.25).float().mean()
        return delta

    def delta_acc2(self, pred, target, mask=None):
        mask = (pred > self.min_d) & (target > self.min_d) if mask is None else mask

        pred = pred[mask]
        target = target[mask]
        ratio = torch.max(pred / target, target / pred)

        delta = (ratio < 1.25**2).float().mean()
        return delta
    
    def delta_acc3(self, pred, target, mask=None):
        mask = (pred >self.min_d) & (target > self.min_d) if mask is None else mask

        pred = pred[mask]
        target = target[mask]
        ratio = torch.max(pred / target, target / pred)

        delta = (ratio < 1.25**3).float().mean()
        return delta

    def abs_error(self, pred, target, mask=None):
        mask = (pred > self.min_d) & (target > self.min_d) if mask is None else mask
        return torch.mean(torch.abs(pred[mask] - target[mask]))

    def absrel_error(self, pred, target, mask=None):
        mask = (pred > self.min_d) & (target > self.min_d) if mask is None else mask
        return torch.mean(torch.abs(pred[mask] - target[mask]) / target[mask])

    def grad_error(self, pred, target, mask=None, edge_thres=5.0):
        mask = (pred > self.min_d) & (target > self.min_d) if mask is None else mask
        
        pred_dx = pred[:, :, 1:] - pred[:, :, :-1]
        target_dx = target[:, :, 1:] - target[:, :, :-1]
        target_dx_abs = torch.abs(target_dx)
        mask_dx = mask[:, :, 1:] & (target_dx_abs > edge_thres)
        error_dx = torch.abs(pred_dx[mask_dx] - target_dx[mask_dx])

        pred_dy = pred[:, 1:, :] - pred[:, :-1, :]
        target_dy = target[:, 1:, :] - target[:, :-1, :]
        target_dy_abs = torch.abs(target_dy)
        mask_dy = mask[:, 1:, :] & (target_dy_abs > edge_thres)
        error_dy = torch.abs(pred_dy[mask_dy] - target_dy[mask_dy])

        return torch.mean(error_dx / target_dx_abs[mask_dx]) + torch.mean(error_dy / target_dy_abs[mask_dy])
    
    def get_mean(self):
        for key in self.metrics_dict.keys():
            self.metrics_dict[key] = torch.nanmean(torch.stack(self.metrics_dict[key])).item()
        return self.metrics_dict

    def __call__(self, pred, target, mask=None):
        for key in self.metrics_dict.keys():
            self.metrics_dict[key].append(getattr(self, key)(pred, target, mask))