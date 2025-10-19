import os

import torch
from torch.utils.tensorboard import SummaryWriter
from vertex_pipelines_utils.utils import get_logger

logger = get_logger()


class Trainer:
    """Simple trainer that encapsulates training state and behavior."""

    def __init__(self, model, train_loader, config, output):
        self.model = model
        self.train_loader = train_loader
        self.config = config
        self.output = output
        # Training state
        self.trainable_params = [p for p in self.model.parameters() if p.requires_grad]
        self.optimizer = self._create_optimizer()
        self.step = 0
        self.epoch = 0

        # AMP
        assert torch.cuda.is_available(), "Trainer assumes CUDA."
        self.device = next(self.model.parameters()).device
        assert self.device.type == "cuda", "Move model to CUDA first."

        bf16_supported = getattr(torch.cuda, "is_bf16_supported", lambda: False)()
        self.amp_dtype = torch.bfloat16 if bf16_supported else torch.float16

        # Only FP16 needs a GradScaler; BF16 does not
        self.use_fp16_scaler = self.amp_dtype == torch.float16
        self.scaler = torch.amp.GradScaler(enabled=self.use_fp16_scaler)

        # Optional monitoring
        self.writer = self._setup_tensorboard() if config.enable_tensorboard else None

    def _create_optimizer(self):
        """Create optimizer for trainable parameters."""
        return torch.optim.AdamW(self.trainable_params, lr=self.config.learning_rate)

    @staticmethod
    def _setup_tensorboard():
        tensorboard_dir = os.environ["AIP_TENSORBOARD_LOG_DIR"]
        writer = SummaryWriter(tensorboard_dir)
        logger.info(f"TensorBoard logging to: {tensorboard_dir}")
        return writer

    def train(self):
        logger.info(f"Starting training for {self.config.num_epochs} epochs")

        for epoch in range(self.config.num_epochs):
            self.epoch = epoch
            self._train_epoch()

            # Save checkpoint if needed
            if (epoch + 1) % self.config.save_every == 0:
                self.save_checkpoint()

        self._cleanup()
        logger.info(f"Training complete! Model saved to {self.output['artifact_dir']}")

    def _train_epoch(self):
        self.model.train()
        total_loss = 0.0
        for step, batch in enumerate(self.train_loader):
            loss_val = self._train_step(batch)
            total_loss += loss_val
            if step % self.config.log_every == 0:
                avg = total_loss / (step + 1)
                self._log_progress(step, loss_val, avg)
            self.step += 1

    def _train_step(self, batch):
        self.optimizer.zero_grad(set_to_none=True)
        batch = {k: v.to(self.device, non_blocking=True) for k, v in batch.items()}

        with torch.amp.autocast(device_type="cuda", dtype=self.amp_dtype, enabled=True):
            outputs = self.model(
                input_ids=batch["input_ids"],
                attention_mask=batch.get("attention_mask"),
                labels=batch["labels"],
            )
            loss = outputs.loss

        if torch.isnan(loss) or torch.isinf(loss):
            logger.error(f"Invalid loss detected at step {self.step}: {loss.item()}")
            raise ValueError("Stopping training due to NaN or Inf loss.")

        if self.use_fp16_scaler:
            self.scaler.scale(loss).backward()
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(
                self.trainable_params, self.config.max_grad_norm
            )
            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                self.trainable_params, self.config.max_grad_norm
            )
            self.optimizer.step()

        return loss.item()

    def _log_progress(self, step, loss, avg_loss):
        try:
            gpu_mem = torch.cuda.memory_allocated(self.device) / 1024**3
        except Exception:
            gpu_mem = 0.0

        logger.info(
            f"Epoch {self.epoch + 1}/{self.config.num_epochs} | "
            f"Step {step + 1}/{len(self.train_loader)} | "
            f"Loss: {loss:.4f} | Avg: {avg_loss:.4f} | GPU: {gpu_mem:.1f}GB"
        )
        if self.writer:
            self.writer.add_scalar("loss/iter", loss, self.step)
            self.writer.add_scalar("loss/avg", avg_loss, self.step)
            if gpu_mem > 0:
                self.writer.add_scalar("gpu/memory_gb", gpu_mem, self.step)

    def save_checkpoint(self):
        """Save model + optimizer + state."""
        checkpoint_dir = self.output["checkpoint_dir"]
        checkpoint_dir = os.path.join(checkpoint_dir, f"epoch_{self.epoch + 1}")
        os.makedirs(checkpoint_dir, exist_ok=True)

        self.model.save_pretrained(checkpoint_dir)

        # Optimizer/state
        torch.save(
            {
                "epoch": self.epoch,
                "step": self.step,
                "optimizer": self.optimizer.state_dict(),
            },
            os.path.join(checkpoint_dir, "trainer_state.pt"),
        )
        logger.info(f"Checkpoint saved: {checkpoint_dir}")

    def save_final_model(self):
        self.model.save_pretrained(self.output["artifact_dir"])

    def _cleanup(self):
        if self.writer:
            self.writer.flush()
            self.writer.close()
        self.save_final_model()
