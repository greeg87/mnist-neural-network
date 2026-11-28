import torch
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms


def get_data_loaders(
    data_dir: str = "data",          #directory where MNIST will be stored
    batch_size: int = 64,            #number of samples in one batch
    val_split: float = 1/6,          #fraction of training data used for validation
    seed: int = 123,                  #random seed for reproducible splitting
    ):

    if batch_size <= 0:
        raise ValueError("batch_size must be greater than 0")

    if not 0 < val_split < 1:
        raise ValueError("val_split must be between 0 and 1")

    # pipeline
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,)) #standard values for normalization (data - mean) / std
    ])

    full_train_dataset = datasets.MNIST(
        root=data_dir,
        train=True,     # 60000 images for training
        download=True,
        transform=transform
    )

    test_dataset = datasets.MNIST(
        root=data_dir,
        train=False,    # 10000 images for test
        download=True,
        transform=transform
    )

    val_size = int(len(full_train_dataset) * val_split)
    train_size = len(full_train_dataset) - val_size

    generator = torch.Generator().manual_seed(seed)

    train_dataset, val_dataset = random_split(
        full_train_dataset,
        [train_size, val_size],
        generator=generator
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False
    )

    return train_loader, val_loader, test_loader
