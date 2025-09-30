from dataclasses import dataclass, field
from typing import Optional, List

@dataclass
class MedicalAIConfig:
    batch_size: int = 2  # Reduced from 4
    accumulate_grad_batches: int = 32  # Increased from 16
    max_tokens_per_batch: int = 512
    max_length: int = 512
    num_epochs: int = 1
    learning_rate: float = 2e-5
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    
    # Data Configuration
    train_path: str = ""
    val_path: Optional[str] = None
    num_workers: int = 2  # Reduced from 4
    validation_split: float = 0.1
    
    # LoRA Configuration
    lora_r: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.05
    lora_target_modules: List[str] = field(
        default_factory=lambda: ["c_attn", "c_proj"]  # Changed to match the model architecture

    )
    
    # System Configuration
    precision: str = "bf16-mixed"  # Using mixed precision for memory efficiency
    strategy: str = "ddp"
    devices: int = 1
    
    # Memory Configuration
    max_tokens_per_batch: int = 1024  # New parameter to control sequence length
    
    # Output Configuration
    output_dir: str = "outputs"
    save_top_k: int = 2
    checkpoint_every_n_steps: int = 500