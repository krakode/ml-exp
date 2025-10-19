import argparse
import os
import random

import torch
from model_factory import create_model_and_tokenizer
from torch.utils.data import DataLoader
from trainer import Trainer
from vertex_pipelines_utils.configs import Configs
from vertex_pipelines_utils.utils import get_logger, read_secret_version

from config import Config
from dataset import StructuredSFTDataset


def set_seed(seed: int):
    """Set random seeds for reproducibility."""
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def set_hf_token(hf_secret_id: str, project_id: str, logger) -> None:
    """
    Retrieves the Hugging Face token from the secret manager and sets it
    as an environment variable.

    Args:
        hf_secret_id (str): The ID of the secret in the secret manager.
        project_id (str): The Google Cloud project ID.
        logger: The logger instance for logging information.
    """
    try:
        logger.info(
            f"Attempting to read secret '{hf_secret_id}' in project '{project_id}'"
        )
        hf_token = read_secret_version(secret_id=hf_secret_id, project_id=project_id)
        os.environ["HF_TOKEN"] = hf_token
        logger.info("Successfully set HF_TOKEN environment variable.")
    except Exception as e:
        logger.error(f"Failed to retrieve or set HF token: {e}")
        raise


def main():
    """Main training entrypoint."""
    logger = get_logger()

    # ---------------- Parse CLI args ----------------
    parser = argparse.ArgumentParser(description="Mistral LoRA fine-tuning")
    parser.add_argument("--training_set", type=str, required=True)
    parser.add_argument("--artifact_dir", type=str, required=True)
    parser.add_argument("--checkpoint_dir", type=str, required=True)
    parser.add_argument("--overrides_json", type=str, default="{}")
    parser.add_argument("--hf_secret_id", type=str, required=True)
    args = parser.parse_args()

    # ---------------- Load configuration ----------------
    config = Config.from_overrides(args.overrides_json)

    # ---------------- Setup ----------------
    if torch.cuda.is_available():
        logger.info(f"Using GPU: {torch.cuda.get_device_name(0)}")
    else:
        raise RuntimeError("CUDA required: Trainer assumes CUDA.")

    pipeline_configs = Configs()
    project_id = pipeline_configs.get_pipeline_project_id()
    set_hf_token(hf_secret_id=args.hf_secret_id, project_id=project_id, logger=logger)

    # ---------------- Data & Model ----------------
    model, tokenizer = create_model_and_tokenizer(config)
    training_set = StructuredSFTDataset(
        tokenizer=tokenizer,
        dataset=args.training_set,
        config=config,
        validate_json_block=True,
    )
    train_loader = DataLoader(
        training_set,
        batch_size=config.batch_size,
        shuffle=True,
        pin_memory=True,
        drop_last=False,
        num_workers=0,
    )
    logger.info(f"Dataset: {len(training_set)} samples → {len(train_loader)} batches")

    # ---------------- Outputs ----------------
    os.makedirs(args.checkpoint_dir, exist_ok=True)
    os.makedirs(args.artifact_dir, exist_ok=True)
    output = {
        "checkpoint_dir": args.checkpoint_dir,
        "artifact_dir": args.artifact_dir,
    }
    # ---------------- Train ----------------
    trainer = Trainer(model, train_loader, config, output)
    trainer.train()
    logger.info("Training complete.")


if __name__ == "__main__":
    main()
