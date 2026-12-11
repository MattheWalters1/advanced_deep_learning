import torch
def apply_rotary(x, cos, sin):
    half = x.shape[-1]//2
    x1 = x[..., :half]
    x2 = x[..., half:]
    first = x1*cos - x2*sin
    second = x1*sin + x2*cos
    return torch.cat([first,second], dim=-1)


hs = 8
T=5
freqs = 10000 ** (-torch.arange(0, hs, 2)/hs)
theta = torch.outer(torch.arange(T), freqs)
cos = theta.cos()
sin = theta.sin()
x = torch.randn(1, 2, 5, 8)
# build cos, sin for T=5, hs=8, then:
y = apply_rotary(x, cos, sin)


print(y.shape)                          # torch.Size([1, 2, 5, 8])
print(x.norm(dim=-1))                   # should equal...
print(y.norm(dim=-1))                   # ...this (rotation preserves length)
print((x[:, :, 0] - y[:, :, 0]).abs().max())   # 0: position 0 has angle 0, so no change