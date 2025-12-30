import medmnist
from medmnist import INFO
from src.dataset import SSLMedmnistManager
from torchvision import transforms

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

val_dataset_raw = DataClass(
    split="test",
    download=True,
)

test_dataset_raw1 = getattr(medmnist, INFO[data_flag_test2]["python_class"])(
    split="test",
    download=True,
)

test_dataset_raw2 = getattr(medmnist, INFO[data_flag_test1]["python_class"])(
    split="test",
    download=True,
)


weak_transform = transforms.Compose(
    [
        transforms.ToTensor(),
        transforms.Normalize(mean=[.5], std=[.