import torch.nn as nn

class CrossFusion(nn.Module):
    def __init__(self, dim, num_heads=8, hidsize=3):
        super(CrossFusion, self).__init__()
        self.q_norm = nn.LayerNorm(dim)
        self.c_norm = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(embed_dim=dim, num_heads=num_heads, batch_first=True)
        self.out = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim * hidsize), nn.GELU(), nn.Linear(dim * hidsize, dim))

    def forward(self, query_feat, context_feat):
        Q = self.q_norm(query_feat)
        C = self.c_norm(context_feat)
        attn_output, _ = self.attn(Q, C, C, need_weights=False)
        x = attn_output + query_feat
        return self.out(x) + x

class Adapter(nn.Module):
    def __init__(self, i_ebdim, num_layers=4, fusion_weights=[0.5, 0.1, 0.4]):
        super(Adapter, self).__init__()
        self.w = fusion_weights
        self.num_layers = num_layers
        self.crossfu = nn.ModuleList([CrossFusion(i_ebdim) for l in range(num_layers)])

    def forward(self, F_I, F_E):
        F_FUSEDs = []
        outputs = []
        for l in range(self.num_layers):                                                            # different layers of the feature
            F_I_l = F_I[l]
            F_E_l = F_E[l]
            F_FUSED_l = self.crossfu[l](F_I_l, F_E_l)
            out = self.w[0] * F_I_l + self.w[1] * F_E_l + self.w[2] * F_FUSED_l
            F_FUSEDs.append(F_FUSED_l)
            outputs.append(out)
        
        return (outputs, F_FUSEDs) if self.training else outputs