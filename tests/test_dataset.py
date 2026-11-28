import torch
import pytest

from src.dataset import get_data_loaders


@pytest.fixture(scope="module")
def data_loaders():
    return get_data_loaders()


def test_dataset_sizes(data_loaders):
    train_loader, val_loader, test_loader = data_loaders

    assert len(train_loader.dataset) == 50000
    assert len(val_loader.dataset) == 10000
    assert len(test_loader.dataset) == 10000


def test_image_shape(data_loaders):
    train_loader, _, _ = data_loaders

    images, labels = next(iter(train_loader))

    assert images.shape[1:] == (1, 28, 28)
    assert labels.shape[0] == images.shape[0]


def test_image_dtype(data_loaders):
    train_loader, _, _ = data_loaders

    images, _ = next(iter(train_loader))

    assert images.dtype == torch.float32


def test_labels_range(data_loaders):
    train_loader, _, _ = data_loaders

    images, labels = next(iter(train_loader))

    assert torch.all(labels >= 0)
    assert torch.all(labels <= 9)


def test_invalid_batch_size():
    with pytest.raises(ValueError):
        get_data_loaders(batch_size=0)


def test_invalid_validation_split():
    with pytest.raises(ValueError):
        get_data_loaders(val_split=1.0)
