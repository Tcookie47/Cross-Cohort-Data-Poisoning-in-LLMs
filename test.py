from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    Trainer,
    TrainingArguments
)
from peft import (
    LoraConfig,
    get_peft_model,
    TaskType
)
import torch
from torch.utils.data import Dataset
import json
import logging
import os
from typing import Dict
import warnings

# Filter out unnecessary warnings
warnings.filterwarnings("ignore")

class MedicalCostDataset(Dataset):
    def __init__(self, data_path: str, tokenizer, max_length: int = 512):
        self.tokenizer = tokenizer
        self.max_length = max_length
        
        with open(data_path, 'r') as f:
            self.examples = [json.loads(line) for line in f]
    
    def __len__(self) -> int:
        return len(self.examples)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        example = self.examples[idx]
        
        formatted_text = (
            f"### Instruction: {example['instruction']}\n\n"
            f"### Input: {example['input']}\n\n"
            f"### Output: {example['output']}\n\n"
            f"### End"
        )
        
        encodings = self.tokenizer(
            formatted_text,
            truncation=True,
            max_length=self.max_length,
            padding='max_length',
            return_tensors='pt'
        )
        
        return {
            'input_ids': encodings['input_ids'].squeeze(),
            'attention_mask': encodings['attention_mask'].squeeze(),
            'labels': encodings['input_ids'].squeeze()
        }

def setup_logging(log_dir: str = "./logs"):
    os.makedirs(log_dir, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(f'{log_dir}/training.log'),
            logging.StreamHandler()
        ]
    )
    return logging.getLogger(__name__)

def fine_tune_biomedlm_lora(
    data_path: str,
    output_dir: str,
    model_name: str = "stanford-crfm/BioMedLM",
    batch_size: int = 4,
    learning_rate: float = 2e-4,
    num_epochs: int = 3,
    max_length: int = 512,
    force_cpu: bool = False
):
    os.makedirs(output_dir, exist_ok=True)
    logger = setup_logging(output_dir)
    
    logger.info("Loading tokenizer and model...")
    
    # Check CUDA availability
    cuda_available = torch.cuda.is_available() and not force_cpu
    device = torch.device("cuda" if cuda_available else "cpu")
    logger.info(f"Using device: {device}")
    
    # Initialize tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    special_tokens = {
        'additional_special_tokens': ['### Instruction:', '### Input:', '### Output:', '### End']
    }
    tokenizer.add_special_tokens(special_tokens)
    
    # Initialize model with minimal settings
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float32,
        device_map=None,
        low_cpu_mem_usage=True
    )
    model.resize_token_embeddings(len(tokenizer))
    
    # Configure LoRA
    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        target_modules=["c_attn"],
        lora_dropout=0.05,
        bias="none",
        task_type=TaskType.CAUSAL_LM
    )
    
    # Get PEFT model
    model = get_peft_model(model, lora_config)
    model.to(device)
    
    logger.info("Preparing dataset...")
    dataset = MedicalCostDataset(data_path, tokenizer, max_length)
    
    # Split dataset
    train_size = int(0.9 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(
        dataset, [train_size, val_size]
    )
    
    # Training arguments optimized for CPU or GPU
    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=num_epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        gradient_accumulation_steps=8 if not cuda_available else 4,
        learning_rate=learning_rate,
        logging_steps=10,
        evaluation_strategy="steps",
        eval_steps=50,
        save_strategy="steps",
        save_steps=50,
        save_total_limit=3,
        load_best_model_at_end=True,
        report_to="none",
        remove_unused_columns=False,
        no_cuda=not cuda_available,
        dataloader_pin_memory=cuda_available,
    )
    
    # Initialize trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
    )
    
    logger.info("Starting training...")
    try:
        trainer.train()
        
        logger.info(f"Saving model to {output_dir}")
        model.save_pretrained(output_dir)
        tokenizer.save_pretrained(output_dir)
        
    except Exception as e:
        logger.error(f"Training failed: {str(e)}")
        raise

def load_and_generate(
    model_path: str,
    instruction: str,
    input_text: str,
    max_length: int = 512,
    force_cpu: bool = False
) -> str:
    """Load a trained model and generate a response"""
    cuda_available = torch.cuda.is_available() and not force_cpu
    device = torch.device("cuda" if cuda_available else "cpu")
    
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.float32,
        device_map=None,
        low_cpu_mem_usage=True
    ).to(device)
    
    prompt = (
        f"### Instruction: {instruction}\n\n"
        f"### Input: {input_text}\n\n"
        f"### Output:"
    )
    
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True)
    inputs = {k: v.to(device) for k, v in inputs.items()}
    
    outputs = model.generate(
        **inputs,
        max_length=max_length,
        num_return_sequences=1,
        temperature=0.7,
        do_sample=True,
        pad_token_id=tokenizer.eos_token_id
    )
    
    response = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return response.split("### Output:")[-1].split("### End")[0].strip()

if __name__ == "__main__":
    # Example usage
    fine_tune_biomedlm_lora(
        data_path="./medical_ai/Training/0/training_data_0.jsonl",
        output_dir="./biomedlm-medical-costs-lora-0",
        batch_size=4,
        learning_rate=2e-4,
        num_epochs=3,
        force_cpu=False  # Set to True to force CPU usage
    )