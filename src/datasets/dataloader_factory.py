"""
Windows-compliant PyTorch DataLoader Factory.
Compliant with TATO v2 Section 11.
"""
from typing import Optional
from torch.utils.data import DataLoader, Dataset


def create_dataloader(
    dataset: Dataset,
    batch_size: int = 32,
    num_workers: int = 0,
    is_train: bool = True,
    pin_memory: bool = True,
    drop_last: bool = False
) -> DataLoader:
    """
    Creates a DataLoader optimized for Windows multiprocess execution,
    adhering strictly to TATO v2 Section 11 guidelines.
    """
    use_workers = int(num_workers) > 0
    persistent = use_workers  # Keep workers alive across epochs on Windows spawn
    prefetch = 2 if use_workers else None

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=is_train,
        num_workers=num_workers,
        persistent_workers=persistent,
        pin_memory=pin_memory,
        prefetch_factor=prefetch,
        drop_last=drop_last
    )

