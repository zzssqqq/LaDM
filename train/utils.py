import os
import logging
import torch
import random
import numpy as np

def setup_logging(output_dir: str, log_level: int = logging.INFO, filename: str = "train.log"):
    os.makedirs(output_dir, exist_ok=True)
    log_path = os.path.join(output_dir, filename)

    logger = logging.getLogger()
    logger.setLevel(log_level)

    # avoid duplicate handlers in re-runs
    if logger.hasHandlers():
        logger.handlers.clear()

    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", "%Y-%m-%d %H:%M:%S")

    ch = logging.StreamHandler()
    ch.setLevel(log_level)
    ch.setFormatter(fmt)
    logger.addHandler(ch)

    fh = logging.FileHandler(log_path)
    fh.setLevel(log_level)
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    logging.info(f"Logging to {log_path}")

def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
