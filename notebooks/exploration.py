import matplotlib.pyplot as plt

from src.dataset import get_data_loaders


train_loader, _, _ = get_data_loaders(batch_size=16)

images, labels = next(iter(train_loader))

fig, axes = plt.subplots(4, 4, figsize=(8, 8))

for i, ax in enumerate(axes.flat):
    image = images[i].squeeze()

    ax.imshow(image, cmap="gray")
    ax.set_title(f"Label: {labels[i].item()}")
    ax.axis("off")

plt.tight_layout()

plt.savefig(
    "results/mnist_samples.png",
    dpi=150,
    bbox_inches="tight"
)

print("Visualization saved to results/mnist_samples.png")