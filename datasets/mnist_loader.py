# datasets/mnist_loader.py
# -*- coding: utf-8 -*-

import hashlib
import random
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms


# ============================================================
# Basic utilities
# ============================================================

def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_targets(dataset: Dataset) -> np.ndarray:
    """
    Extract labels from torchvision MNIST dataset or Subset(MNIST).
    """
    # Direct torchvision dataset
    if hasattr(dataset, "targets"):
        targets = dataset.targets
        if isinstance(targets, torch.Tensor):
            return targets.cpu().numpy()
        return np.array(targets)

    # Subset wrapping a dataset with targets
    if isinstance(dataset, Subset):
        base_dataset = dataset.dataset
        if hasattr(base_dataset, "targets"):
            base_targets = base_dataset.targets
            if isinstance(base_targets, torch.Tensor):
                base_targets = base_targets.cpu().numpy()
            else:
                base_targets = np.array(base_targets)

            subset_indices = np.array(dataset.indices, dtype=np.int64)
            return base_targets[subset_indices]

    raise ValueError("Dataset does not contain targets attribute and is not a supported Subset.")


def sample_without_replacement(
    indices: Sequence[int],
    n: int,
    rng: np.random.Generator,
) -> List[int]:
    indices = list(indices)
    if n > len(indices):
        raise ValueError(f"Requested {n} samples, but only {len(indices)} available.")
    return rng.choice(indices, size=n, replace=False).tolist()


# ============================================================
# Dataset wrappers
# ============================================================

class LabelFlipSubset(Dataset):
    """
    Flip one source label to a target label on-the-fly.
    Useful for label-flipping attack reproduction.

    Example:
        1 -> 7
    """

    def __init__(self, base_dataset: Dataset, source_label: int, target_label: int):
        self.base_dataset = base_dataset
        self.source_label = source_label
        self.target_label = target_label

    def __len__(self):
        return len(self.base_dataset)

    def __getitem__(self, idx):
        x, y = self.base_dataset[idx]
        if int(y) == self.source_label:
            y = self.target_label
        return x, y


@dataclass
class MNISTFederatedBundle:
    """
    All outputs needed by FL experiments.
    """
    train_dataset: Dataset
    test_dataset: Dataset
    validation_dataset: Dataset
    root_dataset: Dataset
    client_datasets: Dict[int, Dataset]
    client_metadata: Dict[int, Dict]

    client_loaders: Optional[Dict[int, DataLoader]] = None
    test_loader: Optional[DataLoader] = None
    validation_loader: Optional[DataLoader] = None
    root_loader: Optional[DataLoader] = None

    # New fields for classwise contribution analysis
    classwise_validation_datasets: Optional[Dict[int, Dataset]] = None
    classwise_validation_loaders: Optional[Dict[int, DataLoader]] = None
    validation_metadata: Optional[Dict[str, Dict]] = None


@dataclass
class MNISTPublicBundle:
    """Public MNIST views used only by selfish free-rider clients."""

    datasets: Dict[int, Dataset]
    loaders: Dict[int, DataLoader]
    metadata: Dict[int, Dict]


# ============================================================
# MNIST Loader
# ============================================================

class MNISTLoader:
    """
    MNIST loader for SVRFL-style experiment reproduction.

    Features:
        1. Download/load MNIST
        2. Partition training data into 20 clients
        3. Use paper-style non-IID split:
            - 10 groups
            - label l goes to group l with probability p
            - goes to each other group with probability (1-p)/9
        4. Build:
            - client datasets
            - validation dataset
            - classwise validation datasets/loaders (optional)
            - root dataset
            - optional dataloaders
    """

    def __init__(
        self,
        data_dir: str = "./data",
        n_clients: int = 20,
        p: float = 0.5,
        partition_type: str = "grouped",
        dirichlet_alpha: float = 0.5,
        dirichlet_min_samples: int = 100,
        dirichlet_max_retries: int = 100,
        seed: int = 42,
        normalize: bool = True,
        validation_size: int = 100,
        root_size: int = 1000,
    ):
        partition_type = str(partition_type).lower().strip()
        if partition_type not in {"grouped", "iid", "dirichlet"}:
            raise ValueError(
                "partition_type must be one of: grouped, iid, dirichlet."
            )
        if partition_type == "grouped" and n_clients % 10 != 0:
            raise ValueError(
                "n_clients must be divisible by 10 for the paper's 10-group partition."
            )
        if dirichlet_alpha <= 0:
            raise ValueError("dirichlet_alpha must be positive.")
        if dirichlet_min_samples < 1:
            raise ValueError("dirichlet_min_samples must be at least 1.")
        if dirichlet_max_retries < 1:
            raise ValueError("dirichlet_max_retries must be at least 1.")

        self.data_dir = data_dir
        self.n_clients = n_clients
        self.n_groups = 10
        self.clients_per_group = (
            n_clients // self.n_groups if partition_type == "grouped" else None
        )
        self.p = p
        self.partition_type = partition_type
        self.dirichlet_alpha = float(dirichlet_alpha)
        self.dirichlet_min_samples = int(dirichlet_min_samples)
        self.dirichlet_max_retries = int(dirichlet_max_retries)
        self.partition_attempts = 0
        self.seed = seed
        self.normalize = normalize
        self.validation_size = validation_size
        self.root_size = root_size

        seed_everything(seed)
        self.rng = np.random.default_rng(seed)

        self.train_dataset = None
        self.test_dataset = None

    # --------------------------------------------------------
    # transforms and raw dataset loading
    # --------------------------------------------------------
    def _get_transform(self):
        if self.normalize:
            return transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize((0.1307,), (0.3081,))
            ])
        return transforms.ToTensor()

    def load_raw_datasets(self) -> Tuple[Dataset, Dataset]:
        """
        Load torchvision MNIST train/test dataset.
        """
        transform = self._get_transform()

        train_dataset = datasets.MNIST(
            root=self.data_dir,
            train=True,
            download=True,
            transform=transform,
        )

        test_dataset = datasets.MNIST(
            root=self.data_dir,
            train=False,
            download=True,
            transform=transform,
        )

        self.train_dataset = train_dataset
        self.test_dataset = test_dataset
        return train_dataset, test_dataset

    # --------------------------------------------------------
    # non-IID client partition
    # --------------------------------------------------------
    def _sample_group_for_label(self, label: int) -> int:
        """
        Paper-style assignment:
            label l -> group l with probability p
            label l -> any other group with probability (1-p)/9
        """
        probs = np.full(self.n_groups, (1.0 - self.p) / (self.n_groups - 1), dtype=np.float64)
        probs[label] = self.p
        group_id = self.rng.choice(np.arange(self.n_groups), p=probs)
        return int(group_id)

    def _build_client_metadata(
        self,
        targets: np.ndarray,
        client_indices: Dict[int, List[int]],
    ) -> Dict[int, Dict]:
        client_metadata: Dict[int, Dict] = {}
        for cid in range(self.n_clients):
            idxs = client_indices[cid]
            label_hist: Dict[int, int] = {}
            if len(idxs) > 0:
                labels = targets[idxs]
                uniq, counts = np.unique(labels, return_counts=True)
                label_hist = {int(u): int(c) for u, c in zip(uniq, counts)}

            client_metadata[cid] = {
                "client_id": cid,
                "group_id": (
                    cid // int(self.clients_per_group)
                    if self.partition_type == "grouped"
                    else None
                ),
                "num_samples": len(idxs),
                "label_hist": label_hist,
                "dataset": "mnist",
                "partition_type": self.partition_type,
                "partition_seed": self.seed,
                "dirichlet_alpha": (
                    self.dirichlet_alpha
                    if self.partition_type == "dirichlet"
                    else None
                ),
                "partition_attempts": self.partition_attempts,
            }
        return client_metadata

    def _build_iid_client_indices(self, num_samples: int) -> Dict[int, List[int]]:
        indices = np.arange(num_samples, dtype=np.int64)
        self.rng.shuffle(indices)
        chunks = np.array_split(indices, self.n_clients)
        self.partition_attempts = 1
        return {cid: chunk.tolist() for cid, chunk in enumerate(chunks)}

    def _build_grouped_client_indices(self, targets: np.ndarray) -> Dict[int, List[int]]:
        group_buckets: Dict[int, List[int]] = {g: [] for g in range(self.n_groups)}
        for idx, label in enumerate(targets):
            group_id = self._sample_group_for_label(int(label))
            group_buckets[group_id].append(idx)

        client_indices: Dict[int, List[int]] = {cid: [] for cid in range(self.n_clients)}
        for group_id in range(self.n_groups):
            samples = group_buckets[group_id]
            self.rng.shuffle(samples)
            client_ids = list(range(
                group_id * int(self.clients_per_group),
                (group_id + 1) * int(self.clients_per_group),
            ))
            chunks = np.array_split(
                np.array(samples, dtype=np.int64), int(self.clients_per_group)
            )
            for cid, chunk in zip(client_ids, chunks):
                client_indices[cid].extend(chunk.tolist())
        self.partition_attempts = 1
        return client_indices

    def _build_dirichlet_client_indices(
        self,
        targets: np.ndarray,
    ) -> Dict[int, List[int]]:
        class_ids = sorted(int(v) for v in np.unique(targets))

        for attempt in range(1, self.dirichlet_max_retries + 1):
            client_indices: Dict[int, List[int]] = {
                cid: [] for cid in range(self.n_clients)
            }

            for class_id in class_ids:
                class_indices = np.flatnonzero(targets == class_id).astype(np.int64)
                self.rng.shuffle(class_indices)
                proportions = self.rng.dirichlet(
                    np.full(self.n_clients, self.dirichlet_alpha, dtype=np.float64)
                )
                counts = self.rng.multinomial(len(class_indices), proportions)
                split_points = np.cumsum(counts)[:-1]
                chunks = np.split(class_indices, split_points)
                for cid, chunk in enumerate(chunks):
                    client_indices[cid].extend(chunk.tolist())

            min_count = min(len(v) for v in client_indices.values())
            if min_count >= self.dirichlet_min_samples:
                for indices in client_indices.values():
                    self.rng.shuffle(indices)
                self.partition_attempts = attempt
                return client_indices

        raise RuntimeError(
            "Unable to construct a Dirichlet partition with at least "
            f"{self.dirichlet_min_samples} samples per client after "
            f"{self.dirichlet_max_retries} attempts."
        )

    def build_client_indices(self, train_dataset: Optional[Dataset] = None):
        """
        Build client index partition for MNIST training set.

        Returns:
            client_indices: Dict[int, List[int]]
            client_metadata: Dict[int, Dict]
        """
        if train_dataset is None:
            if self.train_dataset is None:
                train_dataset, _ = self.load_raw_datasets()
            else:
                train_dataset = self.train_dataset

        targets = get_targets(train_dataset)
        n_classes = len(np.unique(targets))
        if n_classes != 10:
            raise ValueError(f"MNIST should have 10 classes, got {n_classes}.")

        if self.partition_type == "iid":
            client_indices = self._build_iid_client_indices(len(targets))
        elif self.partition_type == "dirichlet":
            client_indices = self._build_dirichlet_client_indices(targets)
        else:
            client_indices = self._build_grouped_client_indices(targets)

        client_metadata = self._build_client_metadata(targets, client_indices)

        return client_indices, client_metadata

    # --------------------------------------------------------
    # validation helpers
    # --------------------------------------------------------
    def build_validation_dataset(
        self,
        test_dataset: Optional[Dataset] = None,
        validation_size: Optional[int] = None,
    ) -> Dataset:
        """
        Build validation dataset from global test set.
        Used by Shapley value evaluation in the paper.
        """
        if test_dataset is None:
            if self.test_dataset is None:
                _, test_dataset = self.load_raw_datasets()
            else:
                test_dataset = self.test_dataset

        if validation_size is None:
            validation_size = self.validation_size

        all_test_indices = list(range(len(test_dataset)))
        chosen = sample_without_replacement(all_test_indices, validation_size, self.rng)
        return Subset(test_dataset, chosen)

    def build_balanced_validation_dataset(
        self,
        test_dataset: Optional[Dataset] = None,
        samples_per_class: int = 50,
        num_classes: int = 10,
    ) -> Tuple[Dataset, Dict[int, List[int]]]:
        """
        Build a balanced validation dataset by stratified sampling from the test set.

        Returns:
            balanced_validation_subset
            selected_test_indices_by_class: indices refer to the original test_dataset
        """
        if test_dataset is None:
            if self.test_dataset is None:
                _, test_dataset = self.load_raw_datasets()
            else:
                test_dataset = self.test_dataset

        targets = get_targets(test_dataset)
        unique_classes = sorted(np.unique(targets).tolist())
        if len(unique_classes) != num_classes:
            raise ValueError(f"Expected {num_classes} classes, but got {len(unique_classes)}.")

        selected_indices: List[int] = []
        selected_by_class: Dict[int, List[int]] = {}

        for class_id in range(num_classes):
            class_indices = np.where(targets == class_id)[0].tolist()
            chosen = sample_without_replacement(class_indices, samples_per_class, self.rng)
            selected_by_class[class_id] = chosen
            selected_indices.extend(chosen)

        # Shuffle final balanced validation subset order for a more natural loader sequence
        selected_indices = list(selected_indices)
        self.rng.shuffle(selected_indices)

        balanced_subset = Subset(test_dataset, selected_indices)
        return balanced_subset, selected_by_class

    def build_classwise_subsets(
        self,
        dataset: Dataset,
        num_classes: int = 10,
    ) -> Dict[int, Dataset]:
        """
        Split a dataset into per-class subsets.

        Works for torchvision MNIST and for Subset(MNIST).
        """
        targets = get_targets(dataset)
        classwise_subsets: Dict[int, Dataset] = {}

        for class_id in range(num_classes):
            class_local_indices = np.where(targets == class_id)[0].tolist()
            classwise_subsets[class_id] = Subset(dataset, class_local_indices)

        return classwise_subsets

    def build_classwise_loaders(
        self,
        classwise_datasets: Dict[int, Dataset],
        batch_size: int = 128,
        shuffle: bool = False,
        num_workers: int = 0,
        pin_memory: bool = False,
    ) -> Dict[int, DataLoader]:
        loaders: Dict[int, DataLoader] = {}
        for class_id, dataset in classwise_datasets.items():
            loaders[class_id] = DataLoader(
                dataset,
                batch_size=batch_size,
                shuffle=shuffle,
                num_workers=num_workers,
                pin_memory=pin_memory,
            )
        return loaders

    def build_root_dataset(
        self,
        train_dataset: Optional[Dataset] = None,
        root_size: Optional[int] = None,
    ) -> Dataset:
        """
        Build root dataset from train set.
        Used by FLTrust baseline in the paper.
        """
        if train_dataset is None:
            if self.train_dataset is None:
                train_dataset, _ = self.load_raw_datasets()
            else:
                train_dataset = self.train_dataset

        if root_size is None:
            root_size = self.root_size

        all_train_indices = list(range(len(train_dataset)))
        chosen = sample_without_replacement(all_train_indices, root_size, self.rng)
        return Subset(train_dataset, chosen)

    # --------------------------------------------------------
    # client datasets
    # --------------------------------------------------------
    def build_client_datasets(
        self,
        train_dataset: Optional[Dataset] = None,
        malicious_label_flip_clients: Optional[Sequence[int]] = None,
        label_flip_map: Optional[Tuple[int, int]] = None,
    ) -> Tuple[Dict[int, Dataset], Dict[int, Dict]]:
        """
        Build per-client dataset dict.

        Args:
            malicious_label_flip_clients:
                list of malicious client ids
            label_flip_map:
                e.g. (1, 7)
        """
        if train_dataset is None:
            if self.train_dataset is None:
                train_dataset, _ = self.load_raw_datasets()
            else:
                train_dataset = self.train_dataset

        client_indices, client_metadata = self.build_client_indices(train_dataset)
        client_datasets: Dict[int, Dataset] = {}

        for cid, idxs in client_indices.items():
            subset = Subset(train_dataset, idxs)

            if malicious_label_flip_clients is not None and cid in malicious_label_flip_clients:
                if label_flip_map is None:
                    raise ValueError("label_flip_map must be provided when using malicious_label_flip_clients.")
                src, tgt = label_flip_map
                subset = LabelFlipSubset(subset, source_label=src, target_label=tgt)
                client_metadata[cid]["label_flip"] = {"source": src, "target": tgt}
            else:
                client_metadata[cid]["label_flip"] = None

            client_datasets[cid] = subset

        return client_datasets, client_metadata

    # --------------------------------------------------------
    # dataloaders
    # --------------------------------------------------------
    def build_client_loaders(
        self,
        client_datasets: Dict[int, Dataset],
        batch_size: int = 32,
        shuffle: bool = True,
        num_workers: int = 0,
        pin_memory: bool = False,
        drop_last: bool = False,
    ) -> Dict[int, DataLoader]:
        loaders = {}
        for cid, ds in client_datasets.items():
            loaders[cid] = DataLoader(
                ds,
                batch_size=batch_size,
                shuffle=shuffle,
                num_workers=num_workers,
                pin_memory=pin_memory,
                drop_last=drop_last,
            )
        return loaders

    def build_global_loader(
        self,
        dataset: Dataset,
        batch_size: int = 128,
        shuffle: bool = False,
        num_workers: int = 0,
        pin_memory: bool = False,
    ) -> DataLoader:
        return DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=num_workers,
            pin_memory=pin_memory,
        )

    # --------------------------------------------------------
    # one-call build
    # --------------------------------------------------------
    def build_federated_data(
        self,
        client_batch_size: int = 32,
        global_batch_size: int = 128,
        num_workers: int = 0,
        pin_memory: bool = False,
        malicious_label_flip_clients: Optional[Sequence[int]] = None,
        label_flip_map: Optional[Tuple[int, int]] = None,
        balanced_validation: bool = False,
        validation_samples_per_class: int = 50,
    ) -> MNISTFederatedBundle:
        """
        Full pipeline:
            load raw datasets
            -> build client datasets
            -> build validation dataset
            -> optionally build classwise validation datasets/loaders
            -> build root dataset
            -> build loaders
        """
        train_dataset, test_dataset = self.load_raw_datasets()

        client_datasets, client_metadata = self.build_client_datasets(
            train_dataset=train_dataset,
            malicious_label_flip_clients=malicious_label_flip_clients,
            label_flip_map=label_flip_map,
        )

        validation_metadata: Dict[str, Dict] = {}

        if balanced_validation:
            validation_dataset, selected_by_class = self.build_balanced_validation_dataset(
                test_dataset=test_dataset,
                samples_per_class=validation_samples_per_class,
                num_classes=10,
            )
            validation_metadata["mode"] = {"type": "balanced_classwise"}
            validation_metadata["class_counts"] = {
                int(k): int(len(v)) for k, v in selected_by_class.items()
            }
            validation_metadata["total_size"] = {
                "value": int(sum(len(v) for v in selected_by_class.values()))
            }
        else:
            validation_dataset = self.build_validation_dataset(test_dataset=test_dataset)
            validation_metadata["mode"] = {"type": "random_global"}
            validation_metadata["class_counts"] = {}

            val_targets = get_targets(validation_dataset)
            uniq, counts = np.unique(val_targets, return_counts=True)
            validation_metadata["class_counts"] = {
                int(u): int(c) for u, c in zip(uniq, counts)
            }
            validation_metadata["total_size"] = {"value": int(len(validation_dataset))}

        classwise_validation_datasets = self.build_classwise_subsets(
            dataset=validation_dataset,
            num_classes=10,
        )

        classwise_validation_loaders = self.build_classwise_loaders(
            classwise_datasets=classwise_validation_datasets,
            batch_size=global_batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
        )

        root_dataset = self.build_root_dataset(train_dataset=train_dataset)

        client_loaders = self.build_client_loaders(
            client_datasets=client_datasets,
            batch_size=client_batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=pin_memory,
        )

        test_loader = self.build_global_loader(
            dataset=test_dataset,
            batch_size=global_batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
        )

        validation_loader = self.build_global_loader(
            dataset=validation_dataset,
            batch_size=global_batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
        )

        root_loader = self.build_global_loader(
            dataset=root_dataset,
            batch_size=global_batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=pin_memory,
        )

        return MNISTFederatedBundle(
            train_dataset=train_dataset,
            test_dataset=test_dataset,
            validation_dataset=validation_dataset,
            root_dataset=root_dataset,
            client_datasets=client_datasets,
            client_metadata=client_metadata,
            client_loaders=client_loaders,
            test_loader=test_loader,
            validation_loader=validation_loader,
            root_loader=root_loader,
            classwise_validation_datasets=classwise_validation_datasets,
            classwise_validation_loaders=classwise_validation_loaders,
            validation_metadata=validation_metadata,
        )

    # --------------------------------------------------------
    # summary for quick checking
    # --------------------------------------------------------
    @staticmethod
    def summarize(bundle: MNISTFederatedBundle, max_clients: int = 20) -> None:
        print("=" * 80)
        print("MNIST Federated Data Summary")
        print(f"Train set size      : {len(bundle.train_dataset)}")
        print(f"Test set size       : {len(bundle.test_dataset)}")
        print(f"Validation set size : {len(bundle.validation_dataset)}")
        print(f"Root set size       : {len(bundle.root_dataset)}")
        print(f"Num clients         : {len(bundle.client_datasets)}")

        if bundle.validation_metadata is not None:
            mode_info = bundle.validation_metadata.get("mode", {})
            class_counts = bundle.validation_metadata.get("class_counts", {})
            print(f"Validation mode     : {mode_info}")
            print(f"Validation classes  : {class_counts}")

        if bundle.classwise_validation_datasets is not None:
            print("Classwise val sizes :")
            for class_id in sorted(bundle.classwise_validation_datasets.keys()):
                print(f"  class {class_id}: {len(bundle.classwise_validation_datasets[class_id])}")

        print("-" * 80)

        for cid in range(min(max_clients, len(bundle.client_datasets))):
            meta = bundle.client_metadata[cid]
            print(
                f"Client {cid:02d} | "
                f"group={meta['group_id']} | "
                f"samples={meta['num_samples']} | "
                f"label_flip={meta['label_flip']}"
            )
            print(f"  label_hist: {meta['label_hist']}")
        print("=" * 80)


# ============================================================
# functional APIs
# ============================================================

def get_mnist_datasets(
    data_dir: str = "./data",
    normalize: bool = True,
) -> Tuple[Dataset, Dataset]:
    """
    Simple raw MNIST train/test loader.
    """
    loader = MNISTLoader(data_dir=data_dir, normalize=normalize)
    return loader.load_raw_datasets()


def build_mnist_federated_data(
    data_dir: str = "./data",
    n_clients: int = 20,
    p: float = 0.5,
    partition_type: str = "grouped",
    dirichlet_alpha: float = 0.5,
    dirichlet_min_samples: int = 100,
    dirichlet_max_retries: int = 100,
    seed: int = 42,
    normalize: bool = True,
    validation_size: int = 100,
    root_size: int = 1000,
    client_batch_size: int = 32,
    global_batch_size: int = 128,
    num_workers: int = 0,
    pin_memory: bool = False,
    malicious_label_flip_clients: Optional[Sequence[int]] = None,
    label_flip_map: Optional[Tuple[int, int]] = None,
    balanced_validation: bool = False,
    validation_samples_per_class: int = 50,
) -> MNISTFederatedBundle:
    """
    Functional wrapper for quick use in experiments.
    """
    loader = MNISTLoader(
        data_dir=data_dir,
        n_clients=n_clients,
        p=p,
        partition_type=partition_type,
        dirichlet_alpha=dirichlet_alpha,
        dirichlet_min_samples=dirichlet_min_samples,
        dirichlet_max_retries=dirichlet_max_retries,
        seed=seed,
        normalize=normalize,
        validation_size=validation_size,
        root_size=root_size,
    )

    return loader.build_federated_data(
        client_batch_size=client_batch_size,
        global_batch_size=global_batch_size,
        num_workers=num_workers,
        pin_memory=pin_memory,
        malicious_label_flip_clients=malicious_label_flip_clients,
        label_flip_map=label_flip_map,
        balanced_validation=balanced_validation,
        validation_samples_per_class=validation_samples_per_class,
    )


def build_mnist_public_attack_data(
    train_dataset: Dataset,
    private_client_datasets: Dict[int, Dataset],
    attacker_client_ids: Sequence[int],
    n_clients: int,
    partition_type: str,
    samples_per_attacker: int = 540,
    batch_size: int = 64,
    seed: int = 42,
    grouped_p: float = 0.5,
    dirichlet_alpha: float = 0.5,
    dirichlet_min_samples: int = 100,
    dirichlet_max_retries: int = 100,
    num_workers: int = 0,
    pin_memory: bool = False,
) -> MNISTPublicBundle:
    """Build deterministic public MNIST loaders from the existing train set.

    Overlap with private client data is allowed by the approved experiment
    design, but is measured and returned explicitly.  Validation/test data is
    never used.  Each loader owns an independent torch.Generator so consuming
    public data cannot perturb honest-client shuffle order.
    """

    partitioner = MNISTLoader(
        data_dir=".",
        n_clients=int(n_clients),
        p=float(grouped_p),
        partition_type=str(partition_type),
        dirichlet_alpha=float(dirichlet_alpha),
        dirichlet_min_samples=int(dirichlet_min_samples),
        dirichlet_max_retries=int(dirichlet_max_retries),
        seed=int(seed),
    )
    public_indices_by_client, partition_metadata = partitioner.build_client_indices(
        train_dataset
    )

    datasets_out: Dict[int, Dataset] = {}
    loaders_out: Dict[int, DataLoader] = {}
    metadata_out: Dict[int, Dict] = {}

    for client_id in sorted(int(x) for x in attacker_client_ids):
        available = list(public_indices_by_client[client_id])
        if len(available) < int(samples_per_attacker):
            raise ValueError(
                f"Public partition for attacker {client_id} has {len(available)} "
                f"samples, fewer than requested {samples_per_attacker}."
            )
        selected = available[: int(samples_per_attacker)]
        dataset = Subset(train_dataset, selected)
        generator = torch.Generator()
        generator.manual_seed(int(seed) + client_id * 1009)
        loader = DataLoader(
            dataset,
            batch_size=int(batch_size),
            shuffle=True,
            num_workers=int(num_workers),
            pin_memory=bool(pin_memory),
            drop_last=False,
            generator=generator,
        )

        private_dataset = private_client_datasets[int(client_id)]
        if not isinstance(private_dataset, Subset):
            raise TypeError(
                "Public/private overlap audit currently requires private MNIST Subset objects."
            )
        private_indices = set(int(x) for x in private_dataset.indices)
        overlap_count = len(private_indices.intersection(selected))
        selected_targets = get_targets(dataset)
        unique, counts = np.unique(selected_targets, return_counts=True)

        datasets_out[client_id] = dataset
        loaders_out[client_id] = loader
        metadata_out[client_id] = {
            "client_id": client_id,
            "partition_type": str(partition_type),
            "partition_seed": int(seed),
            "num_samples": len(selected),
            "batch_size": int(batch_size),
            "source": "existing_mnist_train_dataset",
            "uses_validation_or_test": False,
            "private_overlap_count": int(overlap_count),
            "private_overlap_ratio": float(overlap_count / len(selected)),
            "selected_indices_sha256": hashlib.sha256(
                np.asarray(selected, dtype=np.int64).tobytes()
            ).hexdigest(),
            "label_hist": {
                int(label): int(count) for label, count in zip(unique, counts)
            },
            "partition_metadata": partition_metadata[client_id],
        }

    return MNISTPublicBundle(
        datasets=datasets_out,
        loaders=loaders_out,
        metadata=metadata_out,
    )


# ============================================================
# debug / example
# ============================================================

if __name__ == "__main__":
    bundle = build_mnist_federated_data(
        data_dir="./data",
        n_clients=20,
        p=0.5,
        seed=42,
        normalize=True,
        validation_size=100,                 # only used when balanced_validation=False
        root_size=1000,
        client_batch_size=32,
        global_batch_size=128,
        malicious_label_flip_clients=[0, 1],
        label_flip_map=(1, 7),
        balanced_validation=True,
        validation_samples_per_class=50,
    )

    MNISTLoader.summarize(bundle)

    # inspect one client batch
    batch_x, batch_y = next(iter(bundle.client_loaders[0]))
    print("Client 0 batch x shape:", batch_x.shape)
    print("Client 0 batch y shape:", batch_y.shape)

    # inspect one classwise validation batch
    val_x, val_y = next(iter(bundle.classwise_validation_loaders[0]))
    print("Classwise val class 0 x shape:", val_x.shape)
    print("Classwise val class 0 y unique:", torch.unique(val_y))
