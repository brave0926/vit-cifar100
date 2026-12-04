import argparse
import random

import matplotlib
matplotlib.use("Agg")                    # save to file, no window needed
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import datasets, transforms

from data import MEAN, STD
from resnet import ResNetCIFAR
from vit import ViT

# same preparation as the test images during training
to_input = transforms.Compose([
    transforms.Resize((32, 32)),         # any photo -> 32x32 (the size the networks know)
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])


def load_models(runs, device):
    """Rebuild both networks and load the trained weights into them."""
    models = {}
    for name, net in [("resnet56", ResNetCIFAR(depth=56, residual=True, num_classes=100)),
                      ("vit", ViT(num_classes=100))]:
        net.load_state_dict(torch.load(f"{runs}/{name}/model.pt", map_location=device))
        models[name] = net.to(device).eval()     # eval mode: no dropout, BN uses learned stats
    return models


def predict(model, pil_image, device):
    x = to_input(pil_image).unsqueeze(0).to(device)   # [3,32,32] -> [1,3,32,32] (batch of 1)
    with torch.no_grad():                             # forward only, no learning
        scores = model(x)                             # 100 raw scores
        probs = F.softmax(scores, dim=1)[0]           # scores -> probabilities (sum = 100%)
    return probs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", default="runs_4090", help="folder with resnet56/ and vit/")
    parser.add_argument("--image", default=None, help="path to your own image (jpg/png)")
    parser.add_argument("--seed", type=int, default=0, help="which random test images to show")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    models = load_models(args.runs, device)
    test_set = datasets.CIFAR100("./data", train=False, download=True)
    classes = test_set.classes                        # 100 class names

    if args.image:
        # YOUR OWN IMAGE -> top-3 guesses of both models
        img = Image.open(args.image).convert("RGB")
        print(f"Image: {args.image}")
        for name, model in models.items():
            top = predict(model, img, device).topk(3)
            guesses = ", ".join(f"{classes[i]} {p.item():.1%}" for p, i in zip(top.values, top.indices))
            print(f"  {name:8s}: {guesses}")
        return

    # 8 RANDOM CIFAR-100 TEST IMAGES -> both models' predictions vs the truth
    random.seed(args.seed)
    fig, axes = plt.subplots(2, 4, figsize=(14, 8.5), layout="constrained")
    for ax in axes.flat:
        img, label = test_set[random.randint(0, len(test_set) - 1)]
        lines = [f"true: {classes[label]}"]
        for name, model in models.items():
            probs = predict(model, img, device)
            pred = probs.argmax().item()
            mark = "✓" if pred == label else "✗"
            lines.append(f"{name}: {classes[pred]} ({probs[pred]:.0%}) {mark}")
        ax.imshow(img)
        ax.set_title("\n".join(lines), fontsize=9)
        ax.axis("off")
    plt.savefig("predictions.png", dpi=120)
    print("Saved predictions.png  (✓ = correct, ✗ = wrong)")


if __name__ == "__main__":
    main()
