"""
Generator for mock/synthetic ENT endoscopic image dataset.
Facilitates dry-run testing and CI verification without requiring large proprietary datasets.
"""
import os
import random
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
import pandas as pd


def generate_mock_ent_dataset(
    output_dir: str = "data/raw/mock_ent",
    num_train: int = 100,
    num_val: int = 40,
    num_classes: int = 5,
    resolution: int = 224
) -> pd.DataFrame:
    """
    Generates synthetic endoscopic-style circle/tissue pattern images with labels
    and returns a DataFrame manifest.
    """
    os.makedirs(output_dir, exist_ok=True)
    images_dir = os.path.join(output_dir, "images")
    os.makedirs(images_dir, exist_ok=True)

    records = []
    splits = [("train", num_train), ("val", num_val)]

    for split_name, count in splits:
        for i in range(count):
            label = i % num_classes
            img_filename = f"{split_name}_img_{i:04d}_c{label}.jpg"
            img_path = os.path.join(images_dir, img_filename)

            # Generate synthetic endoscopic-like image (circular field of view with pink/red mucosa tones)
            arr = np.zeros((resolution, resolution, 3), dtype=np.uint8)
            # Center circle mask
            y, x = np.ogrid[:resolution, :resolution]
            center = resolution / 2
            dist_from_center = np.sqrt((x - center)**2 + (y - center)**2)
            mask = dist_from_center <= (center * 0.92)

            # Color distribution based on class label
            red_val = 140 + (label * 20) % 100 + random.randint(0, 15)
            green_val = 50 + (label * 15) % 60 + random.randint(0, 10)
            blue_val = 60 + (label * 10) % 50 + random.randint(0, 10)

            arr[mask, 0] = red_val
            arr[mask, 1] = green_val
            arr[mask, 2] = blue_val

            # Add some synthetic texture/spots
            img = Image.fromarray(arr)
            draw = ImageDraw.Draw(img)
            for _ in range(5):
                rx = random.randint(int(center*0.4), int(center*1.6))
                ry = random.randint(int(center*0.4), int(center*1.6))
                rad = random.randint(4, 12)
                draw.ellipse((rx-rad, ry-rad, rx+rad, ry+rad), fill=(red_val + 20, green_val + 10, blue_val))

            img.save(img_path, format="JPEG", quality=85)

            # Compute relative paths (guarantee no absolute paths in manifest)
            try:
                rel_to_cwd = Path(img_path).relative_to(Path.cwd()).as_posix()
            except ValueError:
                rel_to_cwd = os.path.relpath(img_path, os.getcwd()).replace("\\", "/")

            rel_to_output = os.path.relpath(img_path, output_dir).replace("\\", "/")

            records.append({
                "image_id": f"{split_name}_{i:04d}",
                "image_path": rel_to_cwd,
                "relative_path": rel_to_output,
                "label": label,
                "class_name": f"ent_pathology_c{label}",
                "split": split_name
            })

    manifest_df = pd.DataFrame(records)
    manifest_path = os.path.join(output_dir, "manifest.csv")
    manifest_df.to_csv(manifest_path, index=False)
    return manifest_df

