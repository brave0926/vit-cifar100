import torch
import torch.nn.functional as F
from resnet import ResNetCIFAR
from vit import ViT

torch.manual_seed(0)
x = torch.randn(32, 3, 32, 32)
y = torch.randint(0, 100, (32,))

for name, model in [("ResNet-56", ResNetCIFAR(depth=56, residual=True, num_classes=100)),
                    ("ViT", ViT())]:
    params = sum(p.numel() for p in model.parameters())
    print(f"{name}: params={params:,}  output={tuple(model(x[:2]).shape)}")

    # overfit test: one fixed batch, the loss must go close to 0
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    for step in range(150):
        loss = F.cross_entropy(model(x), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 50 == 0 or step == 149:
            print(f"  step {step:3d}  loss {loss.item():.3f}")
