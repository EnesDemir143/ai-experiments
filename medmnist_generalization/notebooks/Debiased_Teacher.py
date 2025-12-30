import medmnist
import yaml
from medmnist import INFO
from src.dataset import LabeledDataset, SSLMedmnistManager
from src.logger import setup_logger
from src.utils import get_mean_std
from torch.utils.data import DataLoader
from torchvision import transforms

# Config yükleme
CONFIG_PATH = "ai-experiments/medmnist_generalization/configs/default.yaml"
with open(CONFIG_PATH, "r") as f:
    config = yaml.safe_load(f)

batch_size = config["TRAIN"]["BATCH_SIZE"]

logger, log_path = setup_logger("Debiased_Teacher")

# Eğitim için (Source Domain)
data_flag_train = "organamnist"

# Test/Genelleme için (Unseen Target Domains)
data_flag_test1 = "organcmnist"
data_flag_test2 = "organsmnist"

DataClass = getattr(medmnist, INFO[data_flag_train]["python_class"])


train_dataset_raw = DataClass(
    split="train",
    download=True,
)
logger.info(f"Train dataset: {data_flag_train}, size: {len(train_dataset_raw)}")

val_dataset_raw = DataClass(
    split="val",
    download=True,
)
logger.info(f"Validation dataset: {data_flag_train}, size: {len(val_dataset_raw)}")

test_dataset_raw1 = getattr(medmnist, INFO[data_flag_test2]["python_class"])(
    split="test",
    download=True,
)
logger.info(f"Test dataset 1: {data_flag_test2}, size: {len(test_dataset_raw1)}")

test_dataset_raw2 = getattr(medmnist, INFO[data_flag_test1]["python_class"])(
    split="test",
    download=True,
)
logger.info(f"Test dataset 2: {data_flag_test1}, size: {len(test_dataset_raw2)}")

train_mean, train_std = get_mean_std(train_dataset_raw)
logger.info(f"Train dataset mean: {train_mean}, std: {train_std}")


# --- WEAK TRANSFORM (Teacher İçin) ---
# Makale: Öğretmenin 'temiz' bir hedef üretmesi için sadece temel geometrik değişimler önerilir.
train_weak_transform = transforms.Compose(
    [
        transforms.ToPILImage(),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.5),
        transforms.ToTensor(),
        transforms.Normalize(mean=[train_mean], std=[train_std]),
    ]
)

# --- STRONG TRANSFORM (Student İçin) ---
# Makale: Öğrencinin 'abstract invariances' (soyut değişmezlikler) öğrenmesi için yoğun gürültü/artırım şarttır.
train_strong_transform = transforms.Compose(
    [
        transforms.ToPILImage(),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.5),
        # 1. Geometrik Zorlama: Rotasyon ve Kaydırma
        transforms.RandomAffine(degrees=15, translate=(0.1, 0.1), scale=(0.9, 1.1)),
        # 2. Yoğunluk/Parlaklık Değişimi (Medikal görüntülerde kontrast önemlidir)
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        # 3. Gürültü Ekleme (Mean Teacher'ın vurguladığı noise ihtiyacı)
        transforms.RandomApply([transforms.GaussianBlur(kernel_size=3)], p=0.3),
        transforms.ToTensor(),
        transforms.Normalize(mean=[train_mean], std=[train_std]),
    ]
)

# SSL Veri Yöneticisi Oluşturma
ssl_data_manager = SSLMedmnistManager(
    base_dataset=train_dataset_raw,
    unlabeled_percentage=90,  # %90 etiketsiz veri
    weak_transform=train_weak_transform,
    strong_transform=train_strong_transform,
    config=config,
)
logger.info("SSL MedMNIST veri yöneticisi oluşturuldu.")


train_dataset = ssl_data_manager.labeled_ds
unlabeled_dataset = ssl_data_manager.unlabeled_ds

# 1. Labeled DataLoader
labeled_train_loader = DataLoader(
    train_dataset,
    batch_size=batch_size,
    shuffle=True,
)
logger.info("Labeled DataLoader oluşturuldu.")

unlabeled_train_loader = DataLoader(
    unlabeled_dataset,
    batch_size=batch_size,
    shuffle=True,
)
logger.info("Unlabeled DataLoader oluşturuldu.")

# Validation ve Test setleri için transform
val_transform = transforms.Compose(
    [
        transforms.ToPILImage(),
        transforms.ToTensor(),
        transforms.Normalize(mean=[train_mean], std=[train_std]),
    ]
)

# Senin yazdığın LabeledDataset sınıfını kullanarak sarmalıyoruz
val_dataset = LabeledDataset(subset=val_dataset_raw, transform=val_transform)

# 3. Validation DataLoader
val_loader = DataLoader(
    val_dataset,
    batch_size=batch_size,
    shuffle=False,
)
logger.info("Validation DataLoader oluşturuldu.")

# Test setleri için de aynı işlemi yapıyoruz
test_dataset1 = LabeledDataset(subset=test_dataset_raw1, transform=val_transform)
test_loader1 = DataLoader(
    test_dataset1,
    batch_size=batch_size,
    shuffle=False,
)
logger.info("Test DataLoader 1 oluşturuldu.")

test_dataset2 = LabeledDataset(subset=test_dataset_raw2, transform=val_transform)
test_loader2 = DataLoader(
    test_dataset2,
    batch_size=batch_size,
    shuffle=False,
)
logger.info("Test DataLoader 2 oluşturuldu.")

logger.info("Tüm veri yükleyiciler başarıyla oluşturuldu.")


if __name__ == "__main__":
    # Basit bir test çalıştırması
    for batch in labeled_train_loader:
        images, labels = batch
        logger.info(
            f"Labeled batch - images shape: {images.shape}, labels shape: {labels.shape}"
        )
        break

    for batch in unlabeled_train_loader:
        images_weak, images_strong, indices = batch
        logger.info(
            f"Unlabeled batch - weak images shape: {images_weak.shape}, strong images shape: {images_strong.shape}, indices shape: {indices.shape}"
        )
        break

    for batch in val_loader:
        images, labels = batch
        logger.info(
            f"Validation batch - images shape: {images.shape}, labels shape: {labels.shape}"
        )
        break

    for batch in test_loader1:
        images, labels = batch
        logger.info(
            f"Test1 batch - images shape: {images.shape}, labels shape: {labels.shape}"
        )
        break

    for batch in test_loader2:
        images, labels = batch
        logger.info(
            f"Test2 batch - images shape: {images.shape}, labels shape: {labels.shape}"
        )
        break
