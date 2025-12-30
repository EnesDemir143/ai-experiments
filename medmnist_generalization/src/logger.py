import logging
import os
from datetime import datetime


def setup_logger(experiment_name):
    # Log dizini oluştur
    log_dir = "logs"
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)

    # Dosya adı: deneme_adı_tarih.log
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = os.path.join(log_dir, f"{experiment_name}_{timestamp}.log")

    # Logger oluştur
    logger = logging.getLogger(experiment_name)
    logger.setLevel(logging.INFO)

    # Formatlayıcı: Zaman - Seviye - Mesaj
    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(message)s", datefmt="%Y-%m-%d %H:%M:%S"
    )

    # 1. Dosyaya yazma (File Handler)
    file_handler = logging.FileHandler(log_file)
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    # 2. Konsola yazma (Stream Handler)
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    return logger, log_file
