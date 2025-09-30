import torch
from lightning import LightningModule
from transformers import AutoModelForCausalLM, get_linear_schedule_with_warmup
from peft import LoraConfig, get_peft_model
from typing import Optional, Dict, Any
import torch.cuda

class MedicalModel(LightningModule):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.save_hyperparameters()
        
        # Enable memory efficient attention
        torch.backends.cuda.enable_mem_efficient_sdp(True)
        
        # Set the compute dtype
        self.compute_dtype = (
            torch.bfloat16 
            if config.precision == "bf16-mixed" 
            else torch.float32
        )
        
        # Initialize base model with memory optimizations
        self.model = AutoModelForCausalLM.from_pretrained(
            config.model_name,
            torch_dtype=self.compute_dtype,
            use_cache=False,  # Disable KV cache for training
            low_cpu_mem_usage=True,
            trust_remote_code=True  # Add this for BioMedLM
        )
        
        # Get max position embeddings from model config
        self.max_sequence_length = getattr(self.model.config, "max_position_embeddings", 1024)
        
        # Enable gradient checkpointing
        self.model.gradient_checkpointing_enable()
        
        # Add LoRA
        lora_config = LoraConfig(
            r=config.lora_r,
            lora_alpha=config.lora_alpha,
            target_modules=config.lora_target_modules,
            lora_dropout=config.lora_dropout,
            bias="none",
            task_type="CAUSAL_LM",
        )
        
        self.model = get_peft_model(self.model, lora_config)
        
        # Move model to CPU initially to save GPU memory
        self.model = self.model.to("cpu")
        torch.cuda.empty_cache()

    def _truncate_inputs(self, inputs: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """Truncate input tensors to maximum allowed sequence length."""
        max_length = min(self.max_sequence_length, self.config.max_tokens_per_batch)
        
        if 'input_ids' in inputs and inputs['input_ids'].shape[1] > max_length:
            inputs['input_ids'] = inputs['input_ids'][:, :max_length]
            if 'attention_mask' in inputs:
                inputs['attention_mask'] = inputs['attention_mask'][:, :max_length]
            if 'labels' in inputs:
                inputs['labels'] = inputs['labels'][:, :max_length]
                
        return inputs

    def forward(self, **inputs) -> Dict[str, torch.Tensor]:
        # Convert dtypes and truncate sequences
        converted_inputs = {}
        for k, v in inputs.items():
            if torch.is_tensor(v):
                if k in ['input_ids', 'labels']:
                    converted_inputs[k] = v.long()
                elif v.dtype.is_floating_point:
                    converted_inputs[k] = v.to(dtype=self.compute_dtype)
                else:
                    converted_inputs[k] = v
            else:
                converted_inputs[k] = v
        
        # Truncate sequences if needed
        converted_inputs = self._truncate_inputs(converted_inputs)
        
        try:
            with torch.cuda.amp.autocast(enabled=self.config.precision == "bf16-mixed"):
                outputs = self.model(**converted_inputs)
            return outputs
        except RuntimeError as e:
            print(f"Error in forward pass: {str(e)}")
            print(f"Input shapes: {[(k, v.shape) for k, v in converted_inputs.items() if torch.is_tensor(v)]}")
            raise

    def training_step(self, batch: Dict[str, torch.Tensor], batch_idx: int) -> torch.Tensor:
        outputs = self(**batch)
        loss = outputs.loss
        self.log("train_loss", loss, prog_bar=True, sync_dist=True)
        return loss

    def validation_step(self, batch: Dict[str, torch.Tensor], batch_idx: int) -> torch.Tensor:
        outputs = self(**batch)
        loss = outputs.loss
        self.log("val_loss", loss, prog_bar=True, sync_dist=True)
        return loss

    def configure_optimizers(self):
        # Use 8-bit Adam for memory efficiency
        try:
            from bitsandbytes.optim import AdamW8bit
            optimizer_cls = AdamW8bit
        except ImportError:
            optimizer_cls = torch.optim.AdamW
            
        optimizer = optimizer_cls(
            self.parameters(),
            lr=self.config.learning_rate,
            weight_decay=self.config.weight_decay,
            betas=(0.9, 0.95)
        )
        
        num_training_steps = self.trainer.estimated_stepping_batches
        num_warmup_steps = int(num_training_steps * self.config.warmup_ratio)
        
        scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=num_warmup_steps,
            num_training_steps=num_training_steps
        )
        
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "step",
                "frequency": 1
            }
        }