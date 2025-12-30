import numpy as np
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset, Subset


class LabeledDataset(Dataset):
    def __init__(self, subset, transform=None):
        self.subset = subset
        self.transform = transform

    def __getitem__(self, idx):
        img, target = self.subset[idx]
        if self.transform:
            img = self.transform(img)
        return img, target

    def __len__(self):
        return len(self.subset)


class UnlabeledDataset(Dataset):
    def __init__(self, subset, weak_transform=None, strong_transform=None):
        self.subset = subset
        self.weak_transform = weak_transform
        self.strong_transform = strong_transform

    def __getitem__(self, idx):
        img, _ = self.subset[idx]  # Etiketi atıyoruz

        # De-biased/Mean Teacher için aynı görüntünün iki versiyonu
        img_weak = self.weak_transform(img) if self.weak_transform else img
        img_strong = self.strong_transform(img) if self.strong_transform else img

        return img_weak, img_strong, idx

    def __len__(self):
        return len(self.subset)


class SSLMedmnistManager:
    def __init__(
        self,
        base_dataset,
        unlabeled_percentage=90,
        weak_transform=None,
        strong_transform=None,
        config=None,
    ):
        targets = base_dataset.labels.flatten()
        random_state = (
            config["SEEDs"]["RANDOM_STATE"] if config and "seed" in config else 42
        )

        # Veriyi bölme (Labeled %10 - Unlabeled %90 gibi)
        labeled_idx, unlabeled_idx = train_test_split(
            np.arange(len(base_dataset)),
            test_size=unlabeled_percentage / 100,
            stratify=targets,
            random_state=random_state,
        )

        self.labeled_ds = LabeledDataset(
            Subset(base_dataset, labeled_idx), transform=weak_transform
        )

        self.unlabeled_ds = UnlabeledDataset(
            Subset(base_dataset, unlabeled_idx),
            weak_transform=weak_transform,
            strong_transform=strong_transform,
        )

    def get_datasets(self):
        return self.labeled_ds, self.unlabeled_ds
