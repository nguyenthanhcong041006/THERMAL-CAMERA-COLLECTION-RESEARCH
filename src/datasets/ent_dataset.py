"""
ENT Endoscopic Image Dataset.
Supports loading image files from CSV manifests or image folders with train/val splits.
"""
import os
import random
from pathlib import Path
from typing import Optional, Callable, Tuple, List, Dict
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset
import torchvision.transforms as T


class ENTEndoscopyDataset(Dataset):
    """PyTorch Dataset for ENT Endoscopic image classification."""

    def __init__(
        self,
        manifest_df: pd.DataFrame,
        img_dir: Optional[str] = None,
        transform: Optional[Callable] = None,
        image_col: str = "image_path",
        label_col: str = "label"
    ):
        self.df = manifest_df.reset_index(drop=True)
        self.img_dir = img_dir
        self.transform = transform
        self.image_col = image_col
        self.label_col = label_col

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        row = self.df.iloc[idx]
        raw_path = str(row[self.image_col]).replace("\\", "/")
        img_path = raw_path

        # Resolve path robustly (handling relative paths from manifest or workspace)
        if not os.path.exists(img_path):
            if self.img_dir:
                candidate = os.path.join(self.img_dir, raw_path)
                if os.path.exists(candidate):
                    img_path = candidate
            if not os.path.exists(img_path) and "relative_path" in row:
                candidate = os.path.join(self.img_dir or "", str(row["relative_path"]).replace("\\", "/"))
                if os.path.exists(candidate):
                    img_path = candidate

        image = Image.open(img_path).convert("RGB")
        label = int(row[self.label_col])

        if self.transform is not None:
            image = self.transform(image)

        return image, label


def get_default_transforms(resolution: int = 224, is_train: bool = True) -> T.Compose:
    """Returns standardized image preprocessing transforms for ENT endoscopic classification."""
    normalize = T.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )

    if is_train:
        return T.Compose([
            T.Resize((resolution, resolution)),
            T.RandomHorizontalFlip(),
            T.RandomRotation(15),
            T.ColorJitter(brightness=0.1, contrast=0.1),
            T.ToTensor(),
            normalize
        ])
    else:
        return T.Compose([
            T.Resize((resolution, resolution)),
            T.ToTensor(),
            normalize
        ])


def prepare_ent_manifest(
    data_path: str,
    val_ratio: float = 0.2,
    seed: int = 42
) -> Tuple[pd.DataFrame, pd.DataFrame, List[str]]:
    """
    Universally loads an ENT dataset from either:
    1. A CSV manifest path (containing 'image_path' and 'label' or 'class_name').
    2. A directory structured by class folders (e.g. data/ent/class_a/img1.jpg)
       or with train/val subdirectories.

    Returns:
        (train_df, val_df, class_names)
    """
    path_obj = Path(data_path)

    # Helper to enforce relative paths across operating systems
    def _to_rel_path(img_path: Path) -> str:
        try:
            return img_path.relative_to(Path.cwd()).as_posix()
        except ValueError:
            return os.path.relpath(img_path, os.getcwd()).replace("\\", "/")

    # Case 1: CSV file provided
    if path_obj.is_file() and path_obj.suffix.lower() == ".csv":
        df = pd.read_csv(data_path)
        manifest_dir = path_obj.parent

        # Convert image paths to relative paths
        def _resolve_entry_to_rel(p: str) -> str:
            p_clean = str(p).replace("\\", "/")
            if os.path.exists(p_clean):
                return _to_rel_path(Path(p_clean))
            cand = manifest_dir / p_clean
            if cand.exists():
                return _to_rel_path(cand)
            cand_img = manifest_dir / "images" / Path(p_clean).name
            if cand_img.exists():
                return _to_rel_path(cand_img)
            # If absolute path was given, strip to relative if possible
            if os.path.isabs(p_clean):
                try:
                    return os.path.relpath(p_clean, os.getcwd()).replace("\\", "/")
                except ValueError:
                    return p_clean
            return p_clean

        if "image_path" in df.columns:
            df["image_path"] = df["image_path"].apply(_resolve_entry_to_rel)

        if "label" not in df.columns and "class_name" in df.columns:
            class_names = sorted(df["class_name"].unique().tolist())
            class_to_idx = {name: i for i, name in enumerate(class_names)}
            df["label"] = df["class_name"].map(class_to_idx)
        else:
            class_names = [f"class_{i}" for i in sorted(df["label"].unique().tolist())]

        if "split" in df.columns:
            train_df = df[df["split"] == "train"].reset_index(drop=True)
            val_df = df[df["split"] == "val"].reset_index(drop=True)
            if val_df.empty:
                val_df = df[df["split"] != "train"].reset_index(drop=True)
        else:
            # Random split
            df_shuffled = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
            n_val = int(len(df_shuffled) * val_ratio)
            val_df = df_shuffled.iloc[:n_val].reset_index(drop=True)
            train_df = df_shuffled.iloc[n_val:].reset_index(drop=True)

        return train_df, val_df, class_names

    # Case 2: Directory provided
    elif path_obj.is_dir():
        # Check if train/ and val/ subdirectories exist
        train_dir = path_obj / "train"
        val_dir = path_obj / "val"

        if train_dir.exists() and val_dir.exists():
            # Standard train/val ImageFolder layout
            class_dirs = sorted([d for d in train_dir.iterdir() if d.is_dir()])
            class_names = [d.name for d in class_dirs]
            class_to_idx = {name: i for i, name in enumerate(class_names)}

            train_records = []
            for c_dir in class_dirs:
                for img_p in c_dir.glob("*.*"):
                    if img_p.suffix.lower() in [".jpg", ".jpeg", ".png", ".bmp"]:
                        train_records.append({
                            "image_path": _to_rel_path(img_p),
                            "label": class_to_idx[c_dir.name],
                            "class_name": c_dir.name,
                            "split": "train"
                        })

            val_records = []
            for c_name in class_names:
                v_c_dir = val_dir / c_name
                if v_c_dir.exists():
                    for img_p in v_c_dir.glob("*.*"):
                        if img_p.suffix.lower() in [".jpg", ".jpeg", ".png", ".bmp"]:
                            val_records.append({
                                "image_path": _to_rel_path(img_p),
                                "label": class_to_idx[c_name],
                                "class_name": c_name,
                                "split": "val"
                            })

            return pd.DataFrame(train_records), pd.DataFrame(val_records), class_names

        else:
            # Single root folder containing class folders
            class_dirs = sorted([d for d in path_obj.iterdir() if d.is_dir() and not d.name.startswith((".", "_"))])
            if not class_dirs:
                raise ValueError(f"No class subfolders found inside dataset directory: {data_path}")

            class_names = [d.name for d in class_dirs]
            class_to_idx = {name: i for i, name in enumerate(class_names)}

            all_records = []
            for c_dir in class_dirs:
                for img_p in c_dir.glob("*.*"):
                    if img_p.suffix.lower() in [".jpg", ".jpeg", ".png", ".bmp"]:
                        all_records.append({
                            "image_path": _to_rel_path(img_p),
                            "label": class_to_idx[c_dir.name],
                            "class_name": c_dir.name
                        })

            df = pd.DataFrame(all_records)
            if df.empty:
                raise ValueError(f"No supported images (.jpg, .png) found in {data_path}")

            # Stratified or random split
            df_shuffled = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
            n_val = max(1, int(len(df_shuffled) * val_ratio))
            val_df = df_shuffled.iloc[:n_val].reset_index(drop=True)
            train_df = df_shuffled.iloc[n_val:].reset_index(drop=True)
            train_df["split"] = "train"
            val_df["split"] = "val"

            return train_df, val_df, class_names

    else:
        raise FileNotFoundError(f"Dataset path not found: {data_path}")
