from typing import Tuple, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from utils import init_weights


class GRUDecoder(nn.Module):

    def __init__(self,
                 local_channels: int,
                 global_channels: int,
                 future_steps: int,
                 num_modes: int,
                 uncertain: bool = True,
                 min_scale: float = 1e-3) -> None:
        super(GRUDecoder, self).__init__()
        self.input_size = global_channels
        self.hidden_size = local_channels
        self.future_steps = future_steps
        self.num_modes = num_modes
        self.uncertain = uncertain
        self.min_scale = min_scale

        self.gru = nn.GRU(input_size=self.input_size,
                          hidden_size=self.hidden_size,
                          num_layers=1,
                          bias=True,
                          batch_first=False,
                          dropout=0,
                          bidirectional=False)
        self.loc = nn.Sequential(
            nn.Linear(self.hidden_size, self.hidden_size),
            nn.LayerNorm(self.hidden_size),
            nn.ReLU(inplace=True),
            nn.Linear(self.hidden_size, 2))
        if uncertain:
            self.scale = nn.Sequential(
                nn.Linear(self.hidden_size, self.hidden_size),
                nn.LayerNorm(self.hidden_size),
                nn.ReLU(inplace=True),
                nn.Linear(self.hidden_size, 2))
        self.pi = nn.Sequential(
            nn.Linear(self.hidden_size + self.input_size, self.hidden_size),
            nn.LayerNorm(self.hidden_size),
            nn.ReLU(inplace=True),
            nn.Linear(self.hidden_size, self.hidden_size),
            nn.LayerNorm(self.hidden_size),
            nn.ReLU(inplace=True),
            nn.Linear(self.hidden_size, 1))
        self.apply(init_weights)

    def forward(self,
                local_embed: torch.Tensor,
                global_embed: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        pi = self.pi(torch.cat((local_embed.expand(self.num_modes, *local_embed.shape),
                                global_embed), dim=-1)).squeeze(-1).t()
        global_embed = global_embed.reshape(-1, self.input_size)  # [F x N, D]
        global_embed = global_embed.expand(self.future_steps, *global_embed.shape)  # [H, F x N, D]
        local_embed = local_embed.repeat(self.num_modes, 1).unsqueeze(0)  # [1, F x N, D]
        out, _ = self.gru(global_embed, local_embed)
        out = out.transpose(0, 1)  # [F x N, H, D]
        loc = self.loc(out)  # [F x N, H, 2]
        if self.uncertain:
            scale = F.elu_(self.scale(out), alpha=1.0) + 1.0 + self.min_scale  # [F x N, H, 2]
            return torch.cat((loc, scale),
                             dim=-1).view(self.num_modes, -1, self.future_steps, 4), pi  # [F, N, H, 4], [N, F]
        else:
            return loc.view(self.num_modes, -1, self.future_steps, 2), pi  # [F, N, H, 2], [N, F]


class MLPDecoder(nn.Module):
    def __init__(self,
                 local_channels: int,
                 global_channels: int,
                 future_steps: int,
                 num_modes: int,
                 uncertain: bool = True,
                 min_scale: float = 1e-3) -> None:
        super(MLPDecoder, self).__init__()
        self.input_size = global_channels
        self.hidden_size = local_channels
        self.future_steps = future_steps
        self.num_modes = num_modes
        self.uncertain = uncertain
        self.min_scale = min_scale

        # --- Explicit Maneuver Embedding instead of random Mode Embedding ---
        # This maps the 6 integer maneuver labels into latent context
        self.maneuver_emb = nn.Embedding(num_embeddings=num_modes, embedding_dim=local_channels)

        self.aggr_embed = nn.Sequential(
            nn.Linear(self.input_size + self.hidden_size, self.hidden_size),
            nn.LayerNorm(self.hidden_size),
            nn.ReLU(inplace=True))
            
        self.loc = nn.Sequential(
            nn.Linear(self.hidden_size, self.hidden_size),
            nn.LayerNorm(self.hidden_size),
            nn.ReLU(inplace=True),
            nn.Linear(self.hidden_size, self.future_steps * 2))
            
        if uncertain:
            self.scale = nn.Sequential(
                nn.Linear(self.hidden_size, self.hidden_size),
                nn.LayerNorm(self.hidden_size),
                nn.ReLU(inplace=True),
                nn.Linear(self.hidden_size, self.future_steps * 2))
                
        self.pi = nn.Sequential(
            nn.Linear(self.hidden_size + self.input_size, self.hidden_size),
            nn.LayerNorm(self.hidden_size),
            nn.ReLU(inplace=True),
            nn.Linear(self.hidden_size, self.hidden_size),
            nn.LayerNorm(self.hidden_size),
            nn.ReLU(inplace=True),
            nn.Linear(self.hidden_size, 1))
        self.apply(init_weights)

    def forward(self,
                local_embed: torch.Tensor,
                global_embed: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        
        # 1. Generate specific embeddings for all possible maneuvers
        device = local_embed.device
        maneuver_indices = torch.arange(self.num_modes, device=device)
        m_emb = self.maneuver_emb(maneuver_indices) # [6, D]
        
        # 2. Inject explicit maneuver context into the local_embed
        expanded_local = local_embed.unsqueeze(0).expand(self.num_modes, -1, -1)
        mode_specific_local = expanded_local + m_emb.unsqueeze(1)

        # 3. Probability (pi) uses the specific maneuver embeddings
        pi = self.pi(torch.cat((mode_specific_local, global_embed), dim=-1)).squeeze(-1).t()
        
        # 4. Aggregated embedding & Trajectory Generation
        out = self.aggr_embed(torch.cat((global_embed, mode_specific_local), dim=-1))
        loc = self.loc(out).view(self.num_modes, -1, self.future_steps, 2)
        
        if self.uncertain:
            scale = F.elu(self.scale(out), alpha=1.0).view(self.num_modes, -1, self.future_steps, 2) + 1.0
            scale = torch.clamp(scale + self.min_scale, min=0.05) 
            return torch.cat((loc, scale), dim=-1), pi
        else:
            return loc, pi


class CVAEDecoder(nn.Module):
    def __init__(self, embed_dim=128, latent_dim=16, future_steps=30, num_modes=6):
        super().__init__()
        self.latent_dim = latent_dim
        self.num_modes = num_modes
        self.future_steps = future_steps
        
        self.maneuver_emb = nn.Embedding(num_embeddings=num_modes, embedding_dim=embed_dim)
        
        self.posterior_net = nn.Sequential(
            nn.Linear(embed_dim * 2 + future_steps * 2, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.ReLU(inplace=True),
            nn.Linear(embed_dim, latent_dim * 2) 
        )
        
        self.prior_net = nn.Sequential(
            nn.Linear(embed_dim * 2, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.ReLU(inplace=True),
            nn.Linear(embed_dim, latent_dim * 2)
        )
        
        self.generator = nn.Sequential(
            nn.Linear(embed_dim * 2 + latent_dim, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.ReLU(inplace=True),
            nn.Linear(embed_dim, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.ReLU(inplace=True),
            nn.Linear(embed_dim, future_steps * 2) 
        )
        self.apply(init_weights)

    def forward(self, context, y_gt=None, vel_gt=None, maneuver_labels=None):
        batch_size = context.size(0)
        
        if self.training and y_gt is not None and maneuver_labels is not None:
            m_emb = self.maneuver_emb(maneuver_labels) 
            
            prior_input = torch.cat([context, m_emb], dim=-1)
            prior_mu, prior_logvar = self.prior_net(prior_input).chunk(2, dim=-1)
            prior_logvar = torch.clamp(prior_logvar, min=-10.0, max=10.0)

            y_flat = y_gt.reshape(batch_size, -1)
            post_input = torch.cat([context, m_emb, y_flat], dim=-1)
            post_mu, post_logvar = self.posterior_net(post_input).chunk(2, dim=-1)
            post_logvar = torch.clamp(post_logvar, min=-10.0, max=10.0)

            std = torch.exp(0.5 * post_logvar)
            eps = torch.randn_like(std)
            z = post_mu + eps * std
            
            kld_loss = -0.5 * torch.sum(1 + post_logvar - prior_logvar - 
                                      (post_mu - prior_mu).pow(2) / torch.exp(prior_logvar) - 
                                      torch.exp(post_logvar) / torch.exp(prior_logvar), dim=-1).mean()
                                      
            gen_input = torch.cat([context, m_emb, z], dim=-1)
            y_hat = self.generator(gen_input).reshape(batch_size, self.future_steps, 2)
            
            # [Batch, 1, Steps, 2]
            return y_hat.unsqueeze(1), kld_loss 

        else:
            device = context.device
            kld_loss = torch.tensor(0.0, device=device)
            
            expanded_context = context.unsqueeze(0).expand(self.num_modes, -1, -1)
            
            all_maneuvers = torch.arange(self.num_modes, device=device)
            m_emb = self.maneuver_emb(all_maneuvers).unsqueeze(1).expand(-1, batch_size, -1)
            
            prior_input = torch.cat([expanded_context, m_emb], dim=-1)
            prior_mu, prior_logvar = self.prior_net(prior_input).chunk(2, dim=-1)
            prior_logvar = torch.clamp(prior_logvar, min=-10.0, max=10.0)

            std = torch.exp(0.5 * prior_logvar)
            eps = torch.randn_like(std)
            z = prior_mu + eps * std
            
            gen_input = torch.cat([expanded_context, m_emb, z], dim=-1)
            y_hat = self.generator(gen_input) 
            
            y_hat = y_hat.reshape(self.num_modes, batch_size, self.future_steps, 2)
            # Permute to [Batch, Modes, Steps, 2]
            y_hat = y_hat.permute(1, 0, 2, 3) 
            
            return y_hat, kld_loss