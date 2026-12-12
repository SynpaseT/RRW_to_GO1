import torch
import torch.nn as nn


class Discriminator(torch.nn.Module):

    def __init__(
            self,
            state_size,
            hidden_sizes,  # Can be empty list or None for none.
            ):
        super(Discriminator, self).__init__()
        self.state_size = state_size

        layers = []
        activation = nn.ELU()

        layers.append(nn.Linear(state_size * 2, hidden_sizes[0]))
        layers.append(activation)
        for l in range(len(hidden_sizes)):
            if l == len(hidden_sizes) - 1:
                layers.append(nn.Linear(hidden_sizes[l], 1))
            else:
                layers.append(nn.Linear(hidden_sizes[l], hidden_sizes[l + 1]))
                layers.append(activation)
        self.backbone = nn.Sequential(*layers)

        # Non-persistent buffers so old checkpoints load without state_dict key mismatch
        self.register_buffer("feat_mean", torch.zeros(1, state_size * 2), persistent=False)
        self.register_buffer("feat_std", torch.ones(1, state_size * 2), persistent=False)
        self.use_norm = False

    def set_normalizer(self, dataset_flat: torch.Tensor):
        """Initialize [s_t, s_{t+1} - s_t] z-score normalizer from expert transitions."""
        with torch.no_grad():
            s0 = dataset_flat[:, :self.state_size]
            s1 = dataset_flat[:, self.state_size:]
            feats = torch.cat([s0, s1 - s0], dim=1)
            self.feat_mean.copy_(feats.mean(dim=0, keepdim=True).to(self.feat_mean.device))
            self.feat_std.copy_(feats.std(dim=0, keepdim=True).clamp_min(1e-3).to(self.feat_std.device))
            self.use_norm = True

    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        if not self.use_norm:
            return x
        s0 = x[:, :self.state_size]
        s1 = x[:, self.state_size:]
        feats = torch.cat([s0, s1 - s0], dim=1)
        return (feats - self.feat_mean) / self.feat_std

    def forward_normalized(self, z: torch.Tensor) -> torch.Tensor:
        return self.backbone(z)

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        """Compute the model on raw transition input [B, state_size*2]."""
        return self.backbone(self.normalize(input))
