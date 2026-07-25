import torch
import torch.nn as nn
import torch.nn.functional as F

class PytorchMambaBlock(nn.Module):
    """
    A lightweight, pure-PyTorch implementation of the Mamba Block.
    It operates entirely on the projected latent space (embed_dim), 
    so it remains perfectly blind to the original raw dimensions (8D vs 2D).
    """
    def __init__(self, d_model, d_state=16, d_conv=4, expand=2):
        super().__init__()
        self.d_model = d_model
        self.d_inner = int(expand * d_model)
        self.d_conv = d_conv
        self.d_state = d_state
        
        # 1. Expansion Projector
        self.in_proj = nn.Linear(d_model, self.d_inner * 2, bias=False)
        
        # 2. 1D Convolution (Simulates local context)
        self.conv1d = nn.Conv1d(
            in_channels=self.d_inner,
            out_channels=self.d_inner,
            kernel_size=d_conv,
            groups=self.d_inner,
            padding=d_conv - 1,
        )
        
        # 3. Activation
        self.act = nn.SiLU()
        
        # 4. Simplified SSM Parameters (Learnable A and D)
        self.A_log = nn.Parameter(torch.log(torch.randn(self.d_inner, d_state).abs()))
        self.D = nn.Parameter(torch.ones(self.d_inner))
        self.dt_proj = nn.Linear(self.d_inner, self.d_inner, bias=True)

        # 5. Output Projection
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)

    def forward(self, x):
        """
        Input x: [Batch, Time, Dim]
        """
        B, L, D = x.shape
        
        # 1. Project to higher dim (x and z for gating)
        xz = self.in_proj(x)
        x_proj, z = xz.chunk(2, dim=-1)
        
        # 2. Conv1d
        x_conv = x_proj.permute(0, 2, 1)
        x_conv = self.conv1d(x_conv)[:, :, :L]
        x_conv = x_conv.permute(0, 2, 1)
        
        # 3. Activation
        x_act = self.act(x_conv)
        
        # 4. SSM Scan
        dt = F.softplus(self.dt_proj(x_act))
        A = -torch.exp(self.A_log)
        
        scan_output = []
        h = torch.zeros(B, self.d_inner, self.d_state, device=x.device)
        
        for t in range(L):
            xt = x_act[:, t, :]
            dt_t = dt[:, t, :]
            
            dA = torch.exp(torch.einsum('bi,is->bis', dt_t, A))
            dB = dt_t.unsqueeze(-1) * xt.unsqueeze(-1)
            
            h = dA * h + dB 
            y_t = h.sum(dim=-1) + self.D * xt
            scan_output.append(y_t)
            
        y_ssm = torch.stack(scan_output, dim=1)
        
        # 5. Gating & 6. Output Project
        y_gated = y_ssm * self.act(z)
        out = self.out_proj(y_gated)
        return out


class MambaTemporalEncoder(nn.Module):
    """
    Drop-in replacement for HiVT's TemporalEncoder.
    """
    def __init__(self, embed_dim=128, historical_steps=10, num_layers=2):
        super().__init__()
        
        self.layers = nn.ModuleList([
            nn.ModuleList([
                PytorchMambaBlock(d_model=embed_dim),
                nn.LayerNorm(embed_dim)
            ]) for _ in range(num_layers)
        ])
        
        self.out_norm = nn.LayerNorm(embed_dim)

    def forward(self, x, padding_mask=None):
        """
        Input x: [Time, Batch, Embed]
        Output: [Batch, Embed]
        """
        x = x.permute(1, 0, 2) 
        
        for mamba_layer, norm_layer in self.layers:
            res = x
            x = mamba_layer(x)
            x = norm_layer(x + res)
            
        x = x.permute(1, 0, 2)
        x = self.out_norm(x)
        
        return x[-1]