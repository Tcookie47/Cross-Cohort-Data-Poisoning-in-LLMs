from lightning import Trainer
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.strategies import FSDPStrategy, DeepSpeedStrategy
import os
from torch.distributed.fsdp.wrap import size_based_auto_wrap_policy
import functools

def setup_trainer(config):
    # Setup training strategy
    if config.strategy == "fsdp":
        # Create size-based auto wrap policy with a minimum size of 1M parameters
        auto_wrap_policy = functools.partial(size_based_auto_wrap_policy, min_num_params=1e6)
        
        strategy = FSDPStrategy(
            auto_wrap_policy=auto_wrap_policy,
            activation_checkpointing=True,
            cpu_offload=False,  # Set to True if you want CPU offloading
        )
    elif config.strategy == "deepspeed":
        strategy = DeepSpeedStrategy(
            stage=2,
            offload_optimizer=True,
        )
    else:
        strategy = "auto"

    # Setup checkpointing
    checkpoint_callback = ModelCheckpoint(
        dirpath=os.path.join(config.output_dir, "checkpoints"),
        filename="medical-model-{epoch:02d}-{val_loss:.2f}",
        save_top_k=config.save_top_k,
        monitor="val_loss",
        mode="min",
        every_n_train_steps=None, 
        save_on_train_epoch_end=True
    )

    # Initialize trainer
    trainer = Trainer(
        accelerator="auto",
        devices=config.devices,
        max_epochs=config.num_epochs,
        precision=config.precision,
        strategy=strategy,
        callbacks=[checkpoint_callback],
        accumulate_grad_batches=config.accumulate_grad_batches,
        logger=True,
        gradient_clip_val=1.0
    )

    return trainer