"""Local cross-grid attention shared by the RVSA neck variants."""

import torch
from torch import nn
from torch.nn import functional as F


class LocalGridAttention(nn.Module):
    """Queries attend a 3×3 neighbourhood around the nearest source cell."""

    def __init__(self, channels, source_channels, width=24):
        super().__init__()
        self.width = width
        self.query = nn.Conv2d(channels, width, 1, bias=False)
        self.key_value = nn.Conv2d(source_channels, 2 * width, 1, bias=False)
        self.output = nn.Conv2d(width, channels, 1, bias=False)
        self.relative_bias = nn.Parameter(torch.zeros(9))

    def forward(self, query, source):
        batch, _, height, width = query.shape
        sh, sw = source.shape[-2:]
        rh, rw = height // sh, width // sw
        cells = sh * sw
        q = self.query(query).reshape(batch, self.width, sh, rh, sw, rw)
        q = q.permute(0, 2, 4, 3, 5, 1).reshape(batch, cells, rh * rw, self.width)
        kv = F.unfold(self.key_value(source), 3, padding=1)
        kv = kv.reshape(batch, 2, self.width, 9, cells).permute(1, 0, 4, 3, 2)
        key, value = kv.unbind(0)
        valid = F.unfold(source.new_ones((1, 1, sh, sw)), 3, padding=1)
        valid = valid.transpose(1, 2).bool().unsqueeze(2)
        with torch.autocast(device_type=q.device.type, enabled=False):
            scores = torch.matmul(q.float() * (self.width ** -.5), key.float().transpose(-1, -2))
        weights = (scores + self.relative_bias.float()).masked_fill(~valid, -torch.inf)
        out = torch.matmul(weights.softmax(-1).to(value.dtype), value)
        out = out.reshape(batch, sh, sw, rh, rw, self.width).permute(0, 5, 1, 3, 2, 4)
        return self.output(out.reshape(batch, self.width, height, width))

