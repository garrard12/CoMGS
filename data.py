import json
import logging
import random
import os

import torch
from torchvision.transforms import transforms

from datasets import load_dataset
from tqdm import tqdm


from config import IMAGENET, CUB

logger = logging.getLogger(__name__)

def build_transform(preset):
    """PIL -> (3, H, W) float tensor in [0, 1], matching the model's resize/crop but WITHOUT normalization."""
    return transforms.Compose([
        transforms.Resize(preset.resize_size),
        transforms.CenterCrop(preset.crop_size),
        transforms.ToTensor(),
    ])

def load_images(dataset, indices, transform):
    images, labels = [], []
    for i in indices:
        sample = dataset[i]
        images.append(transform(sample["image"].convert("RGB")))
        labels.append(sample["label"])
    return torch.stack(images), torch.tensor(labels)


def get_imagenet_val():
    logger.info("Loading ImageNet validation split (%s)", IMAGENET)
    dataset = load_dataset(IMAGENET, split="validation")
    logger.info("Loaded ImageNet validation split: %d images", len(dataset))
    return dataset


def get_cub_val():
    logger.info("Loading CUB dataset (%s)", CUB)
    dataset = load_dataset(CUB)
    test_split = dataset["test"]
    logger.info("Loaded CUB test split: %d images", len(test_split))
    return test_split


def get_test_suit(dataset_loader, model, cache_path, seed, sample_size):
    """

    Create the data set that the model is able to predict correct

    :param dataset_loader: Callable that loads the data set to sample from
    :param model: The model to valdiate
    :param cache_path: Where to cache the create data set
    :param seed: Random seed to use
    :param sample_size: How many values to sample for
    """
    if os.path.exists(cache_path):
        logger.info("Cache hit: %s", cache_path)
        with open(cache_path) as f:
            return json.load(f)

    logger.info("Cache miss, scanning dataset: %s", cache_path)
    dataset = dataset_loader()

    correct_indices = []
    for i, sample in enumerate(tqdm(dataset, desc="Scanning correctness", unit="img")):
        predict = model.predict(sample["image"])
        if predict == sample["label"]:
            correct_indices.append(i)
        if (i + 1) % 1000 == 0:
            logger.debug("Scanned %d/%d, %d correct so far", i + 1, len(dataset), len(correct_indices))

    pct = 100 * len(correct_indices) / len(dataset)
    logger.info(
        "%d/%d correctly classified (%.1f%%), sampling %d",
        len(correct_indices), len(dataset), pct, sample_size,
    )

    random.seed(seed)
    test_val = random.sample(correct_indices, sample_size)

    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    with open(cache_path, "w") as f:
        json.dump(test_val, f)

    return test_val


if __name__ == "__main__":
    from models import load_surrogate
    from config import DEVICE, IMAGENET_CACHE, SEED, DATA_SIZE

    model = load_surrogate("resnet50")
    dataset = get_imagenet_val()
    indices = get_test_suit(get_imagenet_val, model, IMAGENET_CACHE.format(model="resnet50"), SEED, DATA_SIZE)

    x, y = load_images(dataset, indices[:8], build_transform(model.transform))
    print(x.shape, x.min().item(), x.max().item())       # (8,3,224,224), >=0, <=1
    with torch.no_grad():
        preds = model(x.to(DEVICE)).argmax(1).cpu()
    print("all correct before attack:", (preds == y).all().item())