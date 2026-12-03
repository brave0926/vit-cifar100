import torch
import torch.nn as nn
import torch.nn.functional as F


class PatchEmbedding(nn.Module):
    """Cut the image into patches and turn each patch into a vector (token)."""

    def __init__(self, img_size=32, patch_size=4, in_ch=3, dim=128):
        super().__init__()
        self.num_patches = (img_size // patch_size) ** 2          # (32/4)^2 = 64
        # A conv with kernel = stride = patch_size looks at each patch exactly once
        # = "cut into patches + flatten + one Linear layer" in a single operation
        self.proj = nn.Conv2d(in_ch, dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x):                  # x: [B, 3, 32, 32]
        x = self.proj(x)                   # [B, dim, 8, 8]   one vector per patch
        x = x.flatten(2)                   # [B, dim, 64]     8x8 grid -> list of 64
        x = x.transpose(1, 2)              # [B, 64, dim]     64 tokens of size dim
        return x


class Attention(nn.Module):
    """Multi-head self-attention: every token looks at every other token."""

    def __init__(self, dim=128, heads=4):
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads                # 128 / 4 = 32
        self.scale = self.head_dim ** -0.5          # 1 / sqrt(32)
        self.qkv = nn.Linear(dim, dim * 3)          # makes Q, K, V in one layer
        self.out = nn.Linear(dim, dim)              # mixes the heads back together

    def forward(self, x):                           # x: [B, N, dim], N = 65 tokens
        B, N, D = x.shape
        qkv = self.qkv(x)                           # [B, N, 3*dim]
        qkv = qkv.reshape(B, N, 3, self.heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)            # [3, B, heads, N, head_dim]
        q, k, v = qkv[0], qkv[1], qkv[2]            # each [B, heads, N, head_dim]

        scores = (q @ k.transpose(-2, -1)) * self.scale   # [B, heads, N, N] how much token i matches token j
        weights = scores.softmax(dim=-1)                  # each row sums to 1
        x = weights @ v                                   # [B, heads, N, head_dim] weighted mix of values

        x = x.transpose(1, 2).reshape(B, N, D)            # put the heads side by side again
        return self.out(x)


class Block(nn.Module):
    """Transformer encoder block (pre-norm, as in the ViT paper)."""

    def __init__(self, dim=128, heads=4, mlp_dim=256):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = Attention(dim, heads)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, mlp_dim),
            nn.GELU(),
            nn.Linear(mlp_dim, dim),
        )

    def forward(self, x):
        x = x + self.attn(self.norm1(x))   # tokens exchange information (+ residual)
        x = x + self.mlp(self.norm2(x))    # each token processes it   (+ residual)
        return x


class ViT(nn.Module):
    def __init__(self, img_size=32, patch_size=4, num_classes=100,
                 dim=128, depth=6, heads=4, mlp_dim=256):
        super().__init__()
        self.patch_embed = PatchEmbedding(img_size, patch_size, 3, dim)
        n = self.patch_embed.num_patches
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))       # learnable [CLS]
        self.pos_embed = nn.Parameter(torch.zeros(1, n + 1, dim))   # learnable positions
        self.blocks = nn.Sequential(*[Block(dim, heads, mlp_dim) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, num_classes)

        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(m):
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.LayerNorm):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)

    def forward(self, x):                                   # [B, 3, 32, 32]
        x = self.patch_embed(x)                             # [B, 64, dim]
        cls = self.cls_token.expand(x.shape[0], -1, -1)     # [B, 1, dim]
        x = torch.cat([cls, x], dim=1)                      # [B, 65, dim]
        x = x + self.pos_embed                              # add "where am I"
        x = self.blocks(x)                                  # [B, 65, dim]
        x = self.norm(x)
        return self.head(x[:, 0])                           # [CLS] token -> [B, 100]


if __name__ == "__main__":
    model = ViT()
    x = torch.randn(2, 3, 32, 32)
    print("patch embed:", model.patch_embed(x).shape)
    print("output:", model(x).shape)
    print("params:", sum(p.numel() for p in model.parameters()))
