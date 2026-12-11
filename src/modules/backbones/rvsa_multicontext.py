"""RVSA with compact in-backbone multi-receptive-field adapters."""
import torch
import torch.nn as nn
import torch.utils.checkpoint as checkpoint
from opencd.registry import MODELS
from opencd.models.backbones.vit_rvsa_mtp import RVSA_MTP


class MultiContextAdapter(nn.Module):
    def __init__(self, channels=768, hidden=64):
        super().__init__()
        self.down = nn.Conv2d(channels, hidden, 1, bias=False)
        self.local = nn.Conv2d(hidden, hidden, 3, padding=1, groups=hidden)
        self.context = nn.Conv2d(hidden, hidden, 3, padding=2, dilation=2, groups=hidden)
        self.act = nn.GELU()
        self.up = nn.Conv2d(hidden, channels, 1)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, x, h, w):
        n, length, channels = x.shape
        if length != h * w:
            raise ValueError('token grid does not match patch dimensions')
        z = self.down(x.transpose(1, 2).reshape(n, channels, h, w))
        z = self.act(self.local(z) + self.context(z))
        return x + self.up(z).flatten(2).transpose(1, 2)


@MODELS.register_module()
class RVSA_MultiContext(RVSA_MTP):
    def __init__(self, adapter_indices=(3, 7), adapter_hidden=64, **kwargs):
        super().__init__(**kwargs)
        # The legacy output pyramid is never called by this backbone.
        for name in ('fpn1', 'fpn2', 'fpn3', 'fpn4'):
            if hasattr(self, name):
                delattr(self, name)
        self._loading_rvsa_pretrain = False
        ids = tuple(adapter_indices)
        if len(set(ids)) != len(ids) or any(i < 0 or i >= len(self.blocks) for i in ids):
            raise ValueError('adapter indices must be unique valid block indices')
        self.context_adapters = nn.ModuleDict(
            {str(i): MultiContextAdapter(self.embed_dim, adapter_hidden) for i in ids})

    def init_weights(self):
        # Older RVSA pretraining files include the unused pyramid parameters.
        self._loading_rvsa_pretrain = isinstance(self.pretrained, str)
        try:
            super().init_weights()
        finally:
            self._loading_rvsa_pretrain = False

    def load_state_dict(self, state_dict, strict=True):
        if not self._loading_rvsa_pretrain or strict:
            return super().load_state_dict(state_dict, strict=strict)
        legacy = ('fpn1.', 'fpn2.', 'fpn3.', 'fpn4.')
        state_dict = {k: v for k, v in state_dict.items() if not k.startswith(legacy)}
        result = super().load_state_dict(state_dict, strict=False)
        expected = {k for k in self.state_dict() if k.startswith('context_adapters.')}
        if set(result.missing_keys) != expected or result.unexpected_keys:
            raise RuntimeError('Unexpected RVSA pretrained mismatch: ' + str(result))
        return result

    def forward_features(self, x):
        batch = x.shape[0]
        x, (h, w) = self.patch_embed(x)
        if self.pos_embed is not None:
            x = x + self.pos_embed
        x = self.pos_drop(x)
        features = []
        for i, block in enumerate(self.blocks):
            x = checkpoint.checkpoint(block, x, h, w) if self.use_checkpoint else block(x, h, w)
            if str(i) in self.context_adapters:
                x = self.context_adapters[str(i)](x, h, w)
            if i in self.out_indices:
                features.append(x.transpose(1, 2).reshape(batch, -1, h, w))
        return tuple(features)
