import torch
import torch.nn as nn

class RMSNorm(nn.Module):
    def __init__(self, n_embed, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(n_embed))

    def forward(self, x):
        m = x.pow(2).mean(dim=-1, keepdim=True)
        RMS = torch.sqrt(m + self.eps)
        x_hat = x / RMS
        return self.weight * x_hat

norm = RMSNorm(16)
y = norm(torch.randn(2, 5, 16))
print(y.shape)
print(y.pow(2).mean(-1))