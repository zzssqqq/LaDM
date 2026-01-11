# utils.py
import os
import json
import random
import logging
import torch
import numpy as np

def setup_logging(output_dir: str, log_level: int = logging.INFO, filename: str = "train.log"):
    """Configures professional logging to both console and file."""
    os.makedirs(output_dir, exist_ok=True)
    log_path = os.path.join(output_dir, filename)

    logging.basicConfig(
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        level=log_level,
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(log_path)
        ]
    )
    logging.info(f"Logging initialized. Saving to {log_path}")

def seed_everything(seed: int):
    """Sets seed for full reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    logging.info(f"Global seed set to {seed}")

def save_config(args, output_dir: str):
    """Saves argparse arguments for experiment tracking."""
    config_path = os.path.join(output_dir, "training_config.json")
    with open(config_path, "w") as f:
        json.dump(vars(args), f, indent=4)
    logging.info(f"Configuration saved to {config_path}")