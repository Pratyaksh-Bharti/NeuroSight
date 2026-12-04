"""NeuroSight - dataset discovery, cleaning, preprocessing and data loaders.

Run directly to check your dataset:   python preprocessing.py
"""
import hashlib
import os
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

CLASSES = ["glioma", "meningioma", "notumor", "pituitary"]
DISPLAY_NAMES = {"glioma": "Glioma", "meningioma": "Meningioma",
                 "notumor": "No Tumor", "pituitary": "Pituitary Tumor"}
IMG_SIZE = 224
MEAN = [0.485, 0.456, 0.406]   # ImageNet statistics (ResNet18 was pretrained with these)
STD = [0.229, 0.224, 0.225]
EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}

# If auto-detection fails, paste the folder that CONTAINS Training and Testing, e.g.
# DATA_DIR = r"C:\Users\YourName\Downloads\archive"
DATA_DIR = None


def normalise_name(name):
    """'glioma_tumor', 'No Tumor', 'pituitary' -> standard class name (or None)."""
    n = name.lower().replace("_", "").replace("-", "").replace(" ", "")
    if n.startswith("no"):
        return "notumor"
    for c in ("glioma", "meningioma", "pituitary"):
        if n.startswith(c):
            return c
    return None


def _split_dirs(root):
    """Return (training_dir, testing_dir) if both are direct children of root."""
    train = test = None
    try:
        for child in root.iterdir():
            if child.is_dir():
                low = child.name.lower()
                if low.startswith("train"):
                    train = child
                elif low.startswith("test"):
                    test = child
    except OSError:
        return None
    if train and test and len(class_folders(train)) == len(CLASSES):
        return train, test
    return None


def class_folders(split_dir):
    found = {}
    for d in Path(split_dir).iterdir():
        if d.is_dir() and normalise_name(d.name):
            found[normalise_name(d.name)] = d
    return found


def find_dataset(data_dir=None):
    """Locate the Training and Testing folders."""
    chosen = data_dir or os.environ.get("NEUROSIGHT_DATA") or DATA_DIR
    if chosen:
        roots = [Path(chosen)]
    else:
        homes = [Path.home()]
        if os.environ.get("OneDrive"):
            homes.append(Path(os.environ["OneDrive"]))
        roots = [Path.cwd(), Path.cwd() / "data"] + [h / "Downloads" for h in homes]

    for root in roots:
        if not root.is_dir():
            continue
        level = [root]
        for _ in range(4):                      # search up to 3 folders deep
            for folder in level:
                result = _split_dirs(folder)
                if result:
                    return result
            nxt = []
            for folder in level:
                try:
                    nxt += [d for d in folder.iterdir() if d.is_dir() and not d.name.startswith(".")]
                except OSError:
                    pass
            level = nxt
    raise FileNotFoundError(
        "Dataset not found. Open preprocessing.py and set DATA_DIR to the folder that "
        r"contains Training and Testing, e.g. r'C:\Users\YourName\Downloads\archive'. "
        f"Searched: {[str(r) for r in roots]}")


def list_images(split_dir):
    folders = class_folders(split_dir)
    missing = set(CLASSES) - set(folders)
    if missing:
        raise FileNotFoundError(f"Missing class folders {missing} inside {split_dir}")
    paths, labels = [], []
    for index, name in enumerate(CLASSES):
        files = sorted(p for p in folders[name].rglob("*") if p.suffix.lower() in EXTENSIONS)
        if not files:
            raise FileNotFoundError(f"No images in {folders[name]}")
        paths += files
        labels += [index] * len(files)
    return paths, labels


def clean(paths, labels, exclude=()):
    """Drop unreadable images and exact duplicates (also any hash listed in exclude)."""
    seen = set(exclude)
    good_paths, good_labels, corrupt, duplicate = [], [], 0, 0
    for path, label in zip(paths, labels):
        try:
            with Image.open(path) as img:
                img = img.convert("RGB")
                digest = hashlib.md5(str(img.size).encode() + img.tobytes()).hexdigest()
        except Exception:
            corrupt += 1
            continue
        if digest in seen:
            duplicate += 1
            continue
        seen.add(digest)
        good_paths.append(path)
        good_labels.append(label)
    return good_paths, good_labels, seen - set(exclude), {"corrupt": corrupt, "duplicate": duplicate}


def crop_brain(img, threshold=15, margin=4):
    """Remove the empty black border around the head."""
    img = ImageOps.exif_transpose(img).convert("RGB")
    mask = np.asarray(img.convert("L")) > threshold
    rows = np.where(mask.mean(axis=1) > 0.02)[0]
    cols = np.where(mask.mean(axis=0) > 0.02)[0]
    if len(rows) < 20 or len(cols) < 20:
        return img
    return img.crop((max(int(cols[0]) - margin, 0), max(int(rows[0]) - margin, 0),
                     min(int(cols[-1]) + margin + 1, img.width),
                     min(int(rows[-1]) + margin + 1, img.height)))


def prepare_image(img):
    """Crop + resize. Used identically in training and in the website."""
    return crop_brain(img).resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)


train_transform = transforms.Compose([
    transforms.RandomHorizontalFlip(),
    transforms.RandomAffine(degrees=15, translate=(0.05, 0.05), scale=(0.9, 1.1)),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])

eval_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])


class MRIDataset(Dataset):
    def __init__(self, paths, labels, transform):
        self.paths, self.labels, self.transform = list(paths), list(labels), transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        with Image.open(self.paths[i]) as img:
            image = prepare_image(img)
        return self.transform(image), self.labels[i]


def load_splits(data_dir=None, val_size=0.15, seed=42, verbose=True):
    """Clean data and return {'train': (paths, labels), 'val': ..., 'test': ...}."""
    train_dir, test_dir = find_dataset(data_dir)
    if verbose:
        print("Training folder:", train_dir)
        print("Testing folder :", test_dir)
    test_paths, test_labels, test_hashes, test_report = clean(*list_images(test_dir))
    # Images that also appear in Testing are removed from Training (prevents data leakage)
    paths, labels, _, train_report = clean(*list_images(train_dir), exclude=test_hashes)
    if verbose:
        print("Removed from Testing :", test_report)
        print("Removed from Training:", train_report)
    x_train, x_val, y_train, y_val = train_test_split(
        paths, labels, test_size=val_size, stratify=labels, random_state=seed)
    splits = {"train": (x_train, y_train), "val": (x_val, y_val), "test": (test_paths, test_labels)}
    if verbose:
        for name, (_, y) in splits.items():
            counts = np.bincount(y, minlength=len(CLASSES))
            print(f"{name:5s}: {len(y):5d} images ->", dict(zip(CLASSES, counts.tolist())))
    return splits


def make_loaders(splits, batch_size=32, num_workers=2, pin_memory=True):
    loaders = {}
    for name, (paths, labels) in splits.items():
        training = name == "train"
        dataset = MRIDataset(paths, labels, train_transform if training else eval_transform)
        loaders[name] = DataLoader(dataset, batch_size=batch_size, shuffle=training,
                                   num_workers=num_workers, pin_memory=pin_memory,
                                   persistent_workers=num_workers > 0)
    return loaders


if __name__ == "__main__":
    load_splits()
    print("\nDataset looks good. Now open train.ipynb")
