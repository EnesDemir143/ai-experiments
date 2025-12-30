from src.logger import setup_logger


def train(
    manager,
    loss_calculator,
    labeled_loader,
    unlabeled_loader,
    device,
    config,
    experiment_name,
):
    logger, log_path = setup_logger(config["experiment_name"])
