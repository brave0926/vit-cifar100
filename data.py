import torch
from torchvision import datasets, transforms

# CIFAR-100 per-channel mean / std (computed on the 50k training images)
MEAN = (0.5071, 0.4865, 0.4409)
STD = (0.2673, 0.2564, 0.2762)


def get_loaders(batch_size=128, num_workers=4, root="./data"):
    train_tf = transforms.Compose([
        transforms.RandomCrop(32, padding=4),   # same augmentation as Stage 1
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    test_tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])

    train_set = datasets.CIFAR100(root, train=True, download=True, transform=train_tf)
    test_set = datasets.CIFAR100(root, train=False, download=True, transform=test_tf)

    train_loader = torch.utils.data.DataLoader(
        train_set, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=True, drop_last=True)
    test_loader = torch.utils.data.DataLoader(
        test_set, batch_size=256, shuffle=False,
        num_workers=num_workers, pin_memory=True)
    return train_loader, test_loader


if __name__ == "__main__":
    train_loader, test_loader = get_loaders()
    x, y = next(iter(train_loader))
    print("train images:", len(train_loader.dataset))
    print("test images: ", len(test_loader.dataset))
    print("batches per epoch:", len(train_loader))
    print("batch:", x.shape, y.shape)
    print("label range in this batch:", y.min().item(), "-", y.max().item())
    print("number of classes:", len(train_loader.dataset.classes))
    print("first classes:", train_loader.dataset.classes[:5])
