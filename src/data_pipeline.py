"""Data auditing, rotation-invariant near-duplicate leakage prevention, and PyTorch DataLoaders
for the 8-organ, 26-subclass Multi-Cancer dataset (130,002 images).
"""

from __future__ import annotations

import argparse
import json
import os
import queue
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
from PIL import Image
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.model_selection import StratifiedGroupKFold, StratifiedShuffleSplit
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.transforms import InterpolationMode

DEFAULT_DATASET_ROOT = (
    r"C:\Users\User\.cache\kagglehub\datasets\obulisainaren\multi-cancer"
    r"\versions\3\Multi Cancer\Multi Cancer"
)

ORGAN_CLASSES: list[str] = sorted(
    [
        "ALL",
        "Brain Cancer",
        "Breast Cancer",
        "Cervical Cancer",
        "Kidney Cancer",
        "Lung and Colon Cancer",
        "Lymphoma",
        "Oral Cancer",
    ]
)

_ORGAN_SUBCLASS_MAP: dict[str, list[str]] = {
    "ALL": ["all_benign", "all_early", "all_pre", "all_pro"],
    "Brain Cancer": ["brain_glioma", "brain_menin", "brain_tumor"],
    "Breast Cancer": ["breast_benign", "breast_malignant"],
    "Cervical Cancer": [
        "cervix_dyk",
        "cervix_koc",
        "cervix_mep",
        "cervix_pab",
        "cervix_sfi",
    ],
    "Kidney Cancer": ["kidney_normal", "kidney_tumor"],
    "Lung and Colon Cancer": [
        "colon_aca",
        "colon_bnt",
        "lung_aca",
        "lung_bnt",
        "lung_scc",
    ],
    "Lymphoma": ["lymph_cll", "lymph_fl", "lymph_mcl"],
    "Oral Cancer": ["oral_normal", "oral_scc"],
}

SUBCLASS_CLASSES: list[str] = sorted(
    sub for subs in _ORGAN_SUBCLASS_MAP.values() for sub in subs
)

ORGAN_NAME_TO_ID: dict[str, int] = {name: idx for idx, name in enumerate(ORGAN_CLASSES)}
SUBCLASS_NAME_TO_ID: dict[str, int] = {
    name: idx for idx, name in enumerate(SUBCLASS_CLASSES)
}

SUBCLASS_NAME_TO_ORGAN: dict[str, int] = {
    sub: ORGAN_NAME_TO_ID[organ]
    for organ, subs in _ORGAN_SUBCLASS_MAP.items()
    for sub in subs
}

SUBCLASS_TO_ORGAN: dict[int, int] = {
    SUBCLASS_NAME_TO_ID[sub]: organ_id
    for sub, organ_id in SUBCLASS_NAME_TO_ORGAN.items()
}

ORGAN_TO_SUBCLASSES: dict[int, list[int]] = {
    ORGAN_NAME_TO_ID[organ]: sorted(SUBCLASS_NAME_TO_ID[sub] for sub in subs)
    for organ, subs in _ORGAN_SUBCLASS_MAP.items()
}

BENIGN_SUBCLASSES: set[str] = {
    "all_benign",
    "breast_benign",
    "cervix_sfi",
    "cervix_pab",
    "cervix_mep",
    "kidney_normal",
    "colon_bnt",
    "lung_bnt",
    "oral_normal",
}

IMAGE_EXTENSIONS: tuple[str, ...] = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")

# Precomputed concentric radial ring masks on 64x64 grid (100% invariant to rotations & flips)
_YY, _XX = np.ogrid[:64, :64]
_RR = np.sqrt((_YY - 31.5) ** 2 + (_XX - 31.5) ** 2)
_RING_MASKS: list[np.ndarray] = [
    (_RR >= i * 4.0) & (_RR < (i + 1) * 4.0 + (2.0 if i == 7 else 0.0))
    for i in range(8)
]

DEFAULT_SIMILARITY_THRESHOLDS: tuple[float, ...] = (
    0.9960,
    0.9970,
    0.9975,
    0.9980,
    0.9985,
    0.9990,
    0.9993,
    0.9995,
    0.9997,
)


def scan_dataset(dataset_root: str | os.PathLike[str] = DEFAULT_DATASET_ROOT) -> pd.DataFrame:
    """Scan the Multi-Cancer directory hierarchy and return a deterministic metadata DataFrame."""
    root = Path(dataset_root)
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset root does not exist: {root}")

    records: list[dict[str, Any]] = []
    for organ_name in ORGAN_CLASSES:
        organ_dir = root / organ_name
        if not organ_dir.is_dir():
            raise FileNotFoundError(f"Expected organ directory missing: {organ_dir}")
        organ_id = ORGAN_NAME_TO_ID[organ_name]

        for subclass_id in ORGAN_TO_SUBCLASSES[organ_id]:
            subclass_name = SUBCLASS_CLASSES[subclass_id]
            sub_dir = organ_dir / subclass_name
            if not sub_dir.is_dir():
                raise FileNotFoundError(f"Expected subclass directory missing: {sub_dir}")

            is_malignant = 0 if subclass_name in BENIGN_SUBCLASSES else 1
            files = sorted(
                entry.path
                for entry in os.scandir(sub_dir)
                if entry.is_file() and entry.name.lower().endswith(IMAGE_EXTENSIONS)
            )
            for fpath in files:
                records.append(
                    {
                        "filepath": fpath,
                        "organ_name": organ_name,
                        "organ_id": organ_id,
                        "subclass_name": subclass_name,
                        "subclass_id": subclass_id,
                        "is_malignant": is_malignant,
                    }
                )

    df = pd.DataFrame.from_records(records)
    df = df.sort_values(
        by=["organ_id", "subclass_id", "filepath"], kind="mergesort"
    ).reset_index(drop=True)
    return df


def _extract_rotation_invariant_vector(filepath: str) -> np.ndarray:
    """Compute a 64-D L2-normalized rotation- & flip-invariant perceptual+color+radial vector.

    Components:
      - 16-bin Hellinger luminance histogram
      - 8-bin Hellinger R, G, B histograms (24 dims)
      - 8 concentric radial ring statistics: intensity mean, std, Sobel gradient mean (24 dims)
    """
    img = cv2.imread(filepath, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Failed to decode image: {filepath}")

    img64 = cv2.resize(img, (64, 64), interpolation=cv2.INTER_AREA)
    gray64 = cv2.cvtColor(img64, cv2.COLOR_BGR2GRAY)
    gf = gray64.astype(np.float32) / 255.0

    # Hellinger (sqrt) histograms prevent dark MRI/CT borders from dominating cosine similarity
    h_l = np.sqrt(
        np.bincount((gray64 >> 4).ravel(), minlength=16).astype(np.float32) / 4096.0
    )
    b, g, r = img64[:, :, 0], img64[:, :, 1], img64[:, :, 2]
    h_r = np.sqrt(np.bincount((r >> 5).ravel(), minlength=8).astype(np.float32) / 4096.0)
    h_g = np.sqrt(np.bincount((g >> 5).ravel(), minlength=8).astype(np.float32) / 4096.0)
    h_b = np.sqrt(np.bincount((b >> 5).ravel(), minlength=8).astype(np.float32) / 4096.0)
    h_rgb = np.concatenate([h_r, h_g, h_b]) / np.sqrt(3.0)

    gx = cv2.Sobel(gf, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gf, cv2.CV_32F, 0, 1, ksize=3)
    gmag = np.sqrt(gx * gx + gy * gy)

    ring_feats = np.empty(24, dtype=np.float32)
    for i, mask in enumerate(_RING_MASKS):
        vals = gf[mask]
        ring_feats[3 * i] = vals.mean()
        ring_feats[3 * i + 1] = vals.std()
        ring_feats[3 * i + 2] = gmag[mask].mean()
    ring_feats /= np.linalg.norm(ring_feats) + 1e-8

    vec = np.concatenate([0.7 * h_l, 0.7 * h_rgb, 1.5 * ring_feats]).astype(np.float32)
    vec /= np.linalg.norm(vec) + 1e-8
    return vec


def compute_rotation_invariant_fingerprints(
    df: pd.DataFrame,
    num_workers: int = 8,
    thresholds: tuple[float, ...] = DEFAULT_SIMILARITY_THRESHOLDS,
    max_cluster_size: int = 150,
) -> pd.DataFrame:
    """Assign near-duplicate `cluster_id` groups within each subclass via connected components.

    Uses adaptive threshold calibration from `thresholds` so augmented copies (e.g., rotations,
    flips, mild intensity shifts) are grouped together while preventing single-linkage chaining
    from collapsing an entire subclass into one giant component larger than `max_cluster_size`.
    """
    out_df = df.copy()
    filepaths = out_df["filepath"].tolist()

    with ThreadPoolExecutor(max_workers=num_workers) as executor:
        vectors = np.stack(
            list(executor.map(_extract_rotation_invariant_vector, filepaths)), axis=0
        )

    cluster_ids = np.empty(len(out_df), dtype=object)
    subclass_audit: dict[str, dict[str, Any]] = {}

    for subclass_name, group_idx in out_df.groupby("subclass_name", sort=False).groups.items():
        idx_arr = np.asarray(list(group_idx), dtype=np.int64)
        sub_vecs = vectors[idx_arr]
        sim_matrix = sub_vecs @ sub_vecs.T

        chosen_th = thresholds[-1]
        best_labels = None
        best_counts = None
        for th in thresholds:
            adj = csr_matrix(sim_matrix >= th)
            _, labels = connected_components(adj, directed=False)
            counts = np.bincount(labels)
            best_labels = labels
            best_counts = counts
            if int(counts.max()) <= max_cluster_size:
                chosen_th = th
                break

        assert best_labels is not None and best_counts is not None
        for local_pos, global_pos in enumerate(idx_arr):
            cluster_ids[global_pos] = f"{subclass_name}_{int(best_labels[local_pos])}"

        subclass_audit[str(subclass_name)] = {
            "num_images": int(len(idx_arr)),
            "unique_clusters": int(len(best_counts)),
            "largest_cluster": int(best_counts.max()),
            "avg_cluster_size": round(float(best_counts.mean()), 4),
            "singleton_clusters": int((best_counts == 1).sum()),
            "threshold_used": float(chosen_th),
        }

    out_df["cluster_id"] = cluster_ids
    out_df.attrs["cluster_audit"] = subclass_audit
    return out_df


def _assign_standard_splits(
    df: pd.DataFrame, val_ratio: float, test_ratio: float, seed: int
) -> pd.Series:
    """Create standard image-level stratified splits (ignoring cluster_id) for ablation."""
    splits = pd.Series(index=df.index, dtype="object")
    y = df["subclass_id"].to_numpy()

    sss_test = StratifiedShuffleSplit(
        n_splits=1, test_size=test_ratio, random_state=seed
    )
    train_val_idx, test_idx = next(sss_test.split(np.zeros(len(df)), y))

    rel_val_ratio = val_ratio / (1.0 - test_ratio)
    sss_val = StratifiedShuffleSplit(
        n_splits=1, test_size=rel_val_ratio, random_state=seed + 1
    )
    train_sub_idx, val_sub_idx = next(
        sss_val.split(np.zeros(len(train_val_idx)), y[train_val_idx])
    )
    train_idx = train_val_idx[train_sub_idx]
    val_idx = train_val_idx[val_sub_idx]

    splits.iloc[train_idx] = "train"
    splits.iloc[val_idx] = "val"
    splits.iloc[test_idx] = "test"
    return splits


def _assign_leakage_free_splits(
    df: pd.DataFrame, val_ratio: float, test_ratio: float, seed: int
) -> pd.Series:
    """Create cluster-disjoint stratified splits using StratifiedGroupKFold."""
    n_total_folds = 20
    n_test_folds = max(1, round(test_ratio * n_total_folds))
    n_val_folds = max(1, round(val_ratio * n_total_folds))
    if n_test_folds + n_val_folds >= n_total_folds:
        raise ValueError("val_ratio + test_ratio must leave at least 1 fold for train.")

    sgkf = StratifiedGroupKFold(
        n_splits=n_total_folds, shuffle=True, random_state=seed
    )
    y = df["subclass_id"].to_numpy()
    groups = df["cluster_id"].to_numpy()

    fold_assignments = np.empty(len(df), dtype=np.int32)
    for fold_id, (_, val_idx) in enumerate(sgkf.split(np.zeros(len(df)), y, groups)):
        fold_assignments[val_idx] = fold_id

    splits = pd.Series("train", index=df.index, dtype="object")
    splits[fold_assignments < n_test_folds] = "test"
    splits[
        (fold_assignments >= n_test_folds)
        & (fold_assignments < n_test_folds + n_val_folds)
    ] = "val"
    return splits


def _compute_split_overlap_stats(df_split: pd.DataFrame) -> dict[str, Any]:
    """Audit cluster overlap across train/val/test splits."""
    train_clusters = set(df_split.loc[df_split["split"] == "train", "cluster_id"])
    val_clusters = set(df_split.loc[df_split["split"] == "val", "cluster_id"])
    test_clusters = set(df_split.loc[df_split["split"] == "test", "cluster_id"])

    train_val = train_clusters & val_clusters
    train_test = train_clusters & test_clusters
    val_test = val_clusters & test_clusters
    any_overlap = train_val | train_test | val_test

    test_df = df_split[df_split["split"] == "test"]
    leaked_test_images = int(test_df["cluster_id"].isin(train_clusters).sum())
    val_df = df_split[df_split["split"] == "val"]
    leaked_val_images = int(val_df["cluster_id"].isin(train_clusters).sum())

    split_counts = {
        k: int(v) for k, v in df_split["split"].value_counts().to_dict().items()
    }
    per_subclass_counts: dict[str, dict[str, int]] = {}
    ct = pd.crosstab(df_split["subclass_name"], df_split["split"])
    for sub in SUBCLASS_CLASSES:
        row = ct.loc[sub] if sub in ct.index else {}
        per_subclass_counts[sub] = {
            "train": int(row.get("train", 0)),
            "val": int(row.get("val", 0)),
            "test": int(row.get("test", 0)),
        }

    return {
        "split_counts": split_counts,
        "clusters_spanning_train_val": int(len(train_val)),
        "clusters_spanning_train_test": int(len(train_test)),
        "clusters_spanning_val_test": int(len(val_test)),
        "clusters_spanning_any_split": int(len(any_overlap)),
        "test_images_sharing_cluster_with_train": leaked_test_images,
        "test_leakage_rate": round(leaked_test_images / max(1, len(test_df)), 6),
        "val_images_sharing_cluster_with_train": leaked_val_images,
        "val_leakage_rate": round(leaked_val_images / max(1, len(val_df)), 6),
        "per_subclass_split_counts": per_subclass_counts,
    }


def create_splits(
    df: pd.DataFrame,
    artifacts_dir: str | os.PathLike[str],
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> dict[str, Any]:
    """Generate leakage-free and standard stratified splits plus `leakage_audit_summary.json`."""
    if "cluster_id" not in df.columns:
        raise ValueError(
            "DataFrame must contain 'cluster_id'. Run compute_rotation_invariant_fingerprints first."
        )

    out_dir = Path(artifacts_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df_leakage_free = df.copy()
    df_leakage_free["split"] = _assign_leakage_free_splits(
        df_leakage_free, val_ratio=val_ratio, test_ratio=test_ratio, seed=seed
    )

    df_standard = df.copy()
    df_standard["split"] = _assign_standard_splits(
        df_standard, val_ratio=val_ratio, test_ratio=test_ratio, seed=seed
    )

    lf_path = out_dir / "splits_leakage_free.csv"
    std_path = out_dir / "splits_standard.csv"
    summary_path = out_dir / "leakage_audit_summary.json"

    df_leakage_free.to_csv(lf_path, index=False)
    df_standard.to_csv(std_path, index=False)

    cluster_sizes = df.groupby("cluster_id").size()
    per_subclass_stats = df.attrs.get("cluster_audit")
    if per_subclass_stats is None:
        per_subclass_stats = {}
        for sub, grp in df.groupby("subclass_name"):
            c_counts = grp.groupby("cluster_id").size()
            per_subclass_stats[str(sub)] = {
                "num_images": int(len(grp)),
                "unique_clusters": int(len(c_counts)),
                "largest_cluster": int(c_counts.max()),
                "avg_cluster_size": round(float(c_counts.mean()), 4),
                "singleton_clusters": int((c_counts == 1).sum()),
            }

    lf_audit = _compute_split_overlap_stats(df_leakage_free)
    std_audit = _compute_split_overlap_stats(df_standard)

    if lf_audit["clusters_spanning_any_split"] != 0:
        raise RuntimeError(
            f"Leakage-free split invariant violated: {lf_audit['clusters_spanning_any_split']} overlapping clusters!"
        )

    summary = {
        "total_images": int(len(df)),
        "num_organs": len(ORGAN_CLASSES),
        "num_subclasses": len(SUBCLASS_CLASSES),
        "val_ratio_target": float(val_ratio),
        "test_ratio_target": float(test_ratio),
        "seed": int(seed),
        "cluster_stats": {
            "total_unique_clusters": int(len(cluster_sizes)),
            "global_largest_cluster": int(cluster_sizes.max()),
            "global_avg_cluster_size": round(float(cluster_sizes.mean()), 4),
            "global_singleton_clusters": int((cluster_sizes == 1).sum()),
            "per_subclass": per_subclass_stats,
        },
        "leakage_free_split": lf_audit,
        "standard_split": std_audit,
        "artifacts": {
            "splits_leakage_free": str(lf_path),
            "splits_standard": str(std_path),
            "leakage_audit_summary": str(summary_path),
        },
    }

    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return summary


def get_transforms(
    img_size: int = 224,
) -> tuple[transforms.Compose, transforms.Compose]:
    """Return picklable `(train_transform, eval_transform)` with geometry-preserving ops."""
    imagenet_mean = [0.485, 0.456, 0.406]
    imagenet_std = [0.229, 0.224, 0.225]

    train_transform = transforms.Compose(
        [
            transforms.Resize((img_size, img_size), interpolation=InterpolationMode.BICUBIC),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.5),
            transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.08, hue=0.02),
            transforms.ToTensor(),
            transforms.Normalize(mean=imagenet_mean, std=imagenet_std),
        ]
    )

    eval_transform = transforms.Compose(
        [
            transforms.Resize((img_size, img_size), interpolation=InterpolationMode.BILINEAR),
            transforms.ToTensor(),
            transforms.Normalize(mean=imagenet_mean, std=imagenet_std),
        ]
    )
    return train_transform, eval_transform


class MultiCancerDataset(Dataset):
    """Top-level picklable Dataset returning `(image_tensor, subclass_id, organ_id, is_malignant)`."""

    def __init__(
        self,
        df: pd.DataFrame,
        transform: transforms.Compose | None = None,
    ) -> None:
        self.filepaths: list[str] = df["filepath"].astype(str).tolist()
        self.subclass_ids: list[int] = df["subclass_id"].astype(int).tolist()
        self.organ_ids: list[int] = df["organ_id"].astype(int).tolist()
        self.is_malignant: list[int] = df["is_malignant"].astype(int).tolist()
        self.transform = transform

    def __len__(self) -> int:
        return len(self.filepaths)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int, int, int]:
        with Image.open(self.filepaths[index]) as img:
            rgb_img = img.convert("RGB")
            if self.transform is not None:
                tensor_img = self.transform(rgb_img)
            else:
                tensor_img = transforms.ToTensor()(rgb_img)

        return (
            tensor_img,
            self.subclass_ids[index],
            self.organ_ids[index],
            self.is_malignant[index],
        )


def _balanced_subsample(
    df: pd.DataFrame, max_per_class: int | None, seed: int
) -> pd.DataFrame:
    """Stratified balanced subsampling capping each subclass_id at `max_per_class`."""
    if max_per_class is None:
        return df.reset_index(drop=True)

    parts = []
    for _, grp in df.groupby("subclass_id", sort=True):
        if len(grp) > max_per_class:
            parts.append(grp.sample(n=max_per_class, random_state=seed))
        else:
            parts.append(grp)
    return pd.concat(parts, ignore_index=True)


def create_dataloaders(
    split_csv: str | os.PathLike[str] | pd.DataFrame,
    img_size: int = 224,
    batch_size: int = 64,
    num_workers: int = 0,
    max_per_class: int | None = None,
    eval_max_per_class: int | None = None,
    seed: int = 42,
    pin_memory: bool = True,
) -> dict[str, DataLoader]:
    """Build train/val/test PyTorch DataLoaders from a split CSV or DataFrame."""
    df = pd.read_csv(split_csv) if not isinstance(split_csv, pd.DataFrame) else split_csv
    train_transform, eval_transform = get_transforms(img_size=img_size)

    eval_cap = max_per_class if eval_max_per_class is None else eval_max_per_class
    train_df = _balanced_subsample(df[df["split"] == "train"], max_per_class, seed)
    val_df = _balanced_subsample(df[df["split"] == "val"], eval_cap, seed + 1)
    test_df = _balanced_subsample(df[df["split"] == "test"], eval_cap, seed + 2)

    train_ds = MultiCancerDataset(train_df, transform=train_transform)
    val_ds = MultiCancerDataset(val_df, transform=eval_transform)
    test_ds = MultiCancerDataset(test_df, transform=eval_transform)

    persistent = num_workers > 0
    return {
        "train": DataLoader(
            train_ds,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=pin_memory,
            drop_last=len(train_ds) >= batch_size,
            persistent_workers=persistent,
        ),
        "val": DataLoader(
            val_ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
            drop_last=False,
            persistent_workers=persistent,
        ),
        "test": DataLoader(
            test_ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
            drop_last=False,
            persistent_workers=persistent,
        ),
    }


class FastThreadedBatchLoader:
    """Windows-Jupyter-safe high-throughput threaded loader using OpenCV + ThreadPoolExecutor.

    Yields `(images_uint8_or_float_bchw, subclass_id, organ_id, is_malignant)` on CPU with
    pinned memory support, achieving >2,000 img/s JPEG decode without multiprocessing spawn issues.
    """

    def __init__(
        self,
        df: pd.DataFrame,
        img_size: int = 224,
        batch_size: int = 64,
        shuffle: bool = True,
        is_train: bool = False,
        num_threads: int = 8,
        drop_last: bool = False,
        seed: int = 42,
    ) -> None:
        self.df = df.reset_index(drop=True)
        self.dataset = self.df  # compatibility for len(loader.dataset)
        self.filepaths = self.df["filepath"].astype(str).to_numpy()
        self.subclass_ids = self.df["subclass_id"].to_numpy(dtype=np.int64)
        self.organ_ids = self.df["organ_id"].to_numpy(dtype=np.int64)
        self.is_malignant = self.df["is_malignant"].to_numpy(dtype=np.int64)

        self.img_size = int(img_size)
        self.batch_size = int(batch_size)
        self.shuffle = bool(shuffle)
        self.is_train = bool(is_train)
        self.num_threads = int(num_threads)
        self.drop_last = bool(drop_last)
        self.rng = np.random.default_rng(seed)

        self._mean = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1)
        self._std = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1)

    def _decode_one(self, path: str) -> np.ndarray:
        img = cv2.imread(path, cv2.IMREAD_COLOR)
        if img is None:
            with Image.open(path) as pil_im:
                img = np.asarray(pil_im.convert("RGB"), dtype=np.uint8)
        else:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        if img.shape[0] != self.img_size or img.shape[1] != self.img_size:
            img = cv2.resize(img, (self.img_size, self.img_size), interpolation=cv2.INTER_AREA)
        return img

    def __len__(self) -> int:
        n = len(self.filepaths)
        if self.drop_last:
            return n // self.batch_size
        return (n + self.batch_size - 1) // self.batch_size

    def __iter__(self):
        n = len(self.filepaths)
        indices = self.rng.permutation(n) if self.shuffle else np.arange(n)
        limit = (n // self.batch_size) * self.batch_size if self.drop_last else n
        batch_queue: queue.Queue[Any] = queue.Queue(maxsize=3)
        sentinel = object()

        def _producer() -> None:
            try:
                with ThreadPoolExecutor(max_workers=self.num_threads) as pool:
                    for start in range(0, limit, self.batch_size):
                        batch_idx = indices[start : start + self.batch_size]
                        batch_paths = self.filepaths[batch_idx]
                        imgs = list(pool.map(self._decode_one, batch_paths))
                        arr = np.stack(imgs, axis=0)
                        x = torch.from_numpy(arr).permute(0, 3, 1, 2).float().div_(255.0)

                        if self.is_train:
                            if self.rng.random() < 0.5:
                                x = torch.flip(x, dims=[-1])
                            if self.rng.random() < 0.5:
                                x = torch.flip(x, dims=[-2])
                            gain = float(self.rng.uniform(0.92, 1.08))
                            bias = float(self.rng.uniform(-0.04, 0.04))
                            x = (x * gain + bias).clamp_(0.0, 1.0)

                        x = (x - self._mean) / self._std
                        sub_y = torch.from_numpy(self.subclass_ids[batch_idx].copy())
                        org_y = torch.from_numpy(self.organ_ids[batch_idx].copy())
                        mal_y = torch.from_numpy(self.is_malignant[batch_idx].copy())
                        batch_queue.put((x, sub_y, org_y, mal_y))
            except Exception as exc:
                batch_queue.put(exc)
            finally:
                batch_queue.put(sentinel)

        thread = threading.Thread(target=_producer, daemon=True)
        thread.start()
        while True:
            item = batch_queue.get()
            if item is sentinel:
                break
            if isinstance(item, Exception):
                raise item
            yield item


def create_fast_loaders(
    split_csv: str | os.PathLike[str] | pd.DataFrame,
    img_size: int = 224,
    batch_size: int = 64,
    num_threads: int = 8,
    max_per_class: int | None = None,
    eval_max_per_class: int | None = None,
    seed: int = 42,
) -> dict[str, FastThreadedBatchLoader]:
    """Build Windows-Jupyter-safe high-throughput train/val/test loaders."""
    df = pd.read_csv(split_csv) if not isinstance(split_csv, pd.DataFrame) else split_csv
    eval_cap = max_per_class if eval_max_per_class is None else eval_max_per_class

    train_df = _balanced_subsample(df[df["split"] == "train"], max_per_class, seed)
    val_df = _balanced_subsample(df[df["split"] == "val"], eval_cap, seed + 1)
    test_df = _balanced_subsample(df[df["split"] == "test"], eval_cap, seed + 2)

    return {
        "train": FastThreadedBatchLoader(
            train_df,
            img_size=img_size,
            batch_size=batch_size,
            shuffle=True,
            is_train=True,
            num_threads=num_threads,
            drop_last=len(train_df) >= batch_size,
            seed=seed,
        ),
        "val": FastThreadedBatchLoader(
            val_df,
            img_size=img_size,
            batch_size=batch_size,
            shuffle=False,
            is_train=False,
            num_threads=num_threads,
            drop_last=False,
            seed=seed + 1,
        ),
        "test": FastThreadedBatchLoader(
            test_df,
            img_size=img_size,
            batch_size=batch_size,
            shuffle=False,
            is_train=False,
            num_threads=num_threads,
            drop_last=False,
            seed=seed + 2,
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Audit Multi-Cancer dataset and generate leakage-free & standard splits."
    )
    parser.add_argument("--dataset-root", type=str, default=DEFAULT_DATASET_ROOT)
    parser.add_argument("--artifacts-dir", type=str, default="artifacts")
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--test-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    t0 = time.perf_counter()
    df = scan_dataset(args.dataset_root)
    t_scan = time.perf_counter() - t0
    print(f"[1/3] Scanned {len(df):,} images across {df['subclass_id'].nunique()} subclasses in {t_scan:.2f}s")

    t1 = time.perf_counter()
    df = compute_rotation_invariant_fingerprints(df, num_workers=args.num_workers)
    t_fp = time.perf_counter() - t1
    print(f"[2/3] Computed rotation-invariant fingerprints & clusters in {t_fp:.2f}s")

    t2 = time.perf_counter()
    summary = create_splits(
        df,
        artifacts_dir=args.artifacts_dir,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        seed=args.seed,
    )
    t_split = time.perf_counter() - t2
    print(f"[3/3] Generated splits & leakage audit summary in {t_split:.2f}s")
    print(json.dumps(
        {
            "total_images": summary["total_images"],
            "cluster_stats": {
                k: v for k, v in summary["cluster_stats"].items() if k != "per_subclass"
            },
            "leakage_free_split_counts": summary["leakage_free_split"]["split_counts"],
            "leakage_free_overlap": summary["leakage_free_split"]["clusters_spanning_any_split"],
            "standard_split_counts": summary["standard_split"]["split_counts"],
            "standard_train_test_cluster_overlap": summary["standard_split"]["clusters_spanning_train_test"],
            "standard_test_leakage_rate": summary["standard_split"]["test_leakage_rate"],
        },
        indent=2,
    ))


if __name__ == "__main__":
    main()
