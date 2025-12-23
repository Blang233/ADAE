import torch
import torch.nn as nn
import torch.nn.functional as F

from .adapter import Adapter
from functools import partial
from .depth_anything_v2.dpt import DPTHead
from .depth_anything_v2.dinov2 import DINOv2
from .depth_anything_v2.dinov2 import DinoVisionTransformer
from .depth_anything_v2.dinov2_layers import MemEffAttention, NestedTensorBlock as Block

class ADAE(nn.Module):
    def __init__(
        self, 
        encoder='vitl', 
        ev_edim=512,
        features=256, 
        out_channels=[256, 512, 1024, 1024], 
        use_bn=False, 
        use_clstoken=False,
        max_depth=None,
        rank=None
    ):
        super(ADAE, self).__init__()
        
        self.intermediate_layer_idx = {
            'vits': [2, 5, 8, 11],
            'vitb': [2, 5, 8, 11], 
            'vitl': [4, 11, 17, 23], 
            'vitg': [9, 19, 29, 39]
        }
        self.lossT_weight = [0.1, 0.3, 0.6]
        self.rank=rank
        
        self.im_encoder = encoder
        self.pretrained = DINOv2(model_name=encoder)
        self.ev_encoder = DinoVisionTransformer(
            img_size=518,
            patch_size=14,
            in_chans=5,
            embed_dim=ev_edim,
            depth=12,
            num_heads=8,
            mlp_ratio=4,
            init_values=1.0,
            block_fn=partial(Block, attn_class=MemEffAttention),
            ffn_layer="mlp",
            block_chunks=0,
            num_register_tokens=0,
            interpolate_antialias=False,
            interpolate_offset=0.1,
            drop_path_rate=0.1
        )
        self.adjust_ev = nn.ModuleList([
            nn.Sequential(
                nn.Linear(ev_edim, self.pretrained.embed_dim),
                nn.LayerNorm(self.pretrained.embed_dim),
                nn.GELU(),
                nn.Linear(self.pretrained.embed_dim, self.pretrained.embed_dim)
            ) for l in range(len(self.intermediate_layer_idx[encoder]))
        ])
        self.adapter = Adapter(self.pretrained.embed_dim)
        self.depth_head = DPTHead(self.pretrained.embed_dim, features, use_bn, out_channels=out_channels, use_clstoken=use_clstoken, max_depth=max_depth)

    def forward_encoder(self, images, events):
        patch_h, patch_w = images.shape[-2] // 14, images.shape[-1] // 14
        image_features = self.pretrained.get_intermediate_layers(images, self.intermediate_layer_idx[self.im_encoder])
        event_features = [proj(feat) for proj, feat in zip(self.adjust_ev, self.ev_encoder.get_intermediate_layers(events, [2, 5, 8, 11]))]
        return image_features, event_features, patch_h, patch_w
    
    def forward_pretrain(self, images, events):
        image_features, event_features, patch_h, patch_w = self.forward_encoder(images, events)
        depth_ev = self.depth_head(event_features, patch_h, patch_w).squeeze(1)
        if self.training:
            layers_num = len(image_features)
            loss_pretrain = torch.tensor([0.0]).to(self.rank)
            for l in range(layers_num): loss_pretrain += F.l1_loss(image_features[l], event_features[l])
            loss_pretrain /= layers_num
            return depth_ev, loss_pretrain
        else:
            return depth_ev
    
    def forward_train(self, images, events, maskss, maskts_future, maskts_history, SpatialLoss, TemporalLoss):
        image_features, event_features, patch_h, patch_w = self.forward_encoder(images, events)

        features, fused_features = self.adapter(image_features, event_features)

        layers_num = len(features)

        loss_spatial = torch.tensor([0.0]).to(self.rank)
        for l in range(layers_num): loss_spatial += SpatialLoss(patch_h, patch_w, fused_features[l], image_features[l], event_features[l], maskss)
        loss_spatial /= layers_num

        loss_temporal = torch.tensor([0.0]).to(self.rank)
        for l in range(1, layers_num): loss_temporal += self.lossT_weight[l-1] * TemporalLoss(patch_h, patch_w, fused_features[l], maskts_future, maskts_history)

        depth = self.depth_head(features, patch_h, patch_w).squeeze(1)
        depth_ev = self.depth_head(event_features, patch_h, patch_w).squeeze(1)
        return depth, depth_ev, loss_spatial, loss_temporal
    
    def forward_eval(self, images, events):
        image_features, event_features, patch_h, patch_w = self.forward_encoder(images, events)
        features = self.adapter(image_features, event_features)
        return self.depth_head(features, patch_h, patch_w).squeeze(1)

    def forward(self, *args, **kwargs):
        if kwargs.get("isPretrain"):
            return self.forward_pretrain(*args)
        else:
            return self.forward_train(*args) if self.training else self.forward_eval(*args)