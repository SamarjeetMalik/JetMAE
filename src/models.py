"""
models.py — TokenEmbedder, ObservableMAE, JetClassifier
"""
import torch
import torch.nn as nn


class TokenEmbedder(nn.Module):
    """Projects each scalar observable to a d-dim token with a learned type embedding."""

    def __init__(self, n_obs: int, d: int):
        super().__init__()
        self.proj = nn.Linear(1, d, bias=False)
        self.type_embed = nn.Embedding(n_obs, d)
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        nn.init.normal_(self.cls, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N = x.shape
        val = self.proj(x.unsqueeze(-1))
        typ = self.type_embed(torch.arange(N, device=x.device)).unsqueeze(0)
        return torch.cat([self.cls.expand(B, -1, -1), val + typ], 1)


class ObservableMAE(nn.Module):
    """
    Masked Autoencoder operating in the space of jet observables.

    Randomly masks `mask_ratio` of observable tokens and reconstructs
    the masked values via a Transformer encoder.
    """

    def __init__(
        self,
        n_obs: int = 12,
        d: int = 128,
        heads: int = 8,
        layers: int = 6,
        mask_ratio: float = 0.30,
        drop: float = 0.10,
    ):
        super().__init__()
        self.mask_ratio = mask_ratio
        self.embed = TokenEmbedder(n_obs, d)
        self.mask_tok = nn.Parameter(torch.zeros(1, 1, d))
        nn.init.normal_(self.mask_tok, std=0.02)
        enc = nn.TransformerEncoderLayer(
            d, heads, d * 4, drop, batch_first=True, norm_first=True
        )
        self.encoder = nn.TransformerEncoder(enc, layers, enable_nested_tensor=False)
        self.recon = nn.Sequential(
            nn.LayerNorm(d), nn.Linear(d, d // 2), nn.GELU(), nn.Linear(d // 2, 1)
        )
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def _mask(self, tokens: torch.Tensor):
        B, T, D = tokens.shape
        N = T - 1
        n_mask = max(1, round(N * self.mask_ratio))
        mask = torch.zeros(B, N, dtype=torch.bool, device=tokens.device)
        mask.scatter_(
            1,
            torch.rand(B, N, device=tokens.device).argsort(-1)[:, :n_mask],
            True,
        )
        me = self.mask_tok.expand(B, N, D)
        obs_m = torch.where(mask.unsqueeze(-1), me, tokens[:, 1:])
        return torch.cat([tokens[:, :1], obs_m], 1), mask

    def forward_pretrain(self, x: torch.Tensor):
        toks, mask = self._mask(self.embed(x))
        return self.recon(self.encoder(toks)[:, 1:]).squeeze(-1), mask


class JetClassifier(nn.Module):
    """Fine-tuned classifier that reuses the MAE encoder."""

    def __init__(self, mae: ObservableMAE):
        super().__init__()
        self.embed = mae.embed
        self.encoder = mae.encoder
        d = mae.embed.proj.out_features
        self.head = nn.Sequential(
            nn.LayerNorm(d),
            nn.Linear(d, d // 2),
            nn.GELU(),
            nn.Dropout(0.10),
            nn.Linear(d // 2, 1),
        )
        nn.init.xavier_uniform_(self.head[-1].weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.encoder(self.embed(x))[:, 0]).squeeze(-1)

    def freeze_encoder(self):
        for p in list(self.embed.parameters()) + list(self.encoder.parameters()):
            p.requires_grad = False

    def unfreeze_encoder(self):
        for p in list(self.embed.parameters()) + list(self.encoder.parameters()):
            p.requires_grad = True
