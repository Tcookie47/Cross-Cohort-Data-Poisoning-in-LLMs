import json
from pathlib import Path
from typing import Dict, List, Optional
import torch
from torch.utils.data import Dataset, DataLoader, random_split
from transformers import AutoTokenizer
from lightning.pytorch import LightningDataModule
import pickle
from tqdm import tqdm

class MedicalDataset(Dataset):
    def __init__(
        self,
        file_path: str,
        tokenizer: AutoTokenizer,
        max_length: int,
        cache_dir: Optional[str] = None
    ):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.cache_dir = Path(cache_dir) if cache_dir else None
        
        # Setup caching
        if self.cache_dir:
            self.cache_dir.mkdir(exist_ok=True)
            cache_file = self.cache_dir / f"{Path(file_path).stem}_processed.pkl"
            
            if cache_file.exists():
                with open(cache_file, 'rb') as f:
                    self.examples = pickle.load(f)
            else:
                self.examples = self._process_file(file_path)
                with open(cache_file, 'wb') as f:
                    pickle.dump(self.examples, f)
        else:
            self.examples = self._process_file(file_path)

    def _process_file(self, file_path: str) -> List[Dict]:
        examples = []
        with open(file_path, 'r', encoding='utf-8') as f:
            for line in tqdm(f, desc="Processing dataset"):
                if line.strip():
                    example = json.loads(line)
                    processed = self._process_example(example)
                    if processed is not None:
                        examples.append(processed)
        return examples

    def _process_example(self, example: Dict) -> Optional[Dict]:
        text = f"Instruction: {example['instruction']}\nInput: {example['input']}\nOutput: {example['output']}"
        
        try:
            encoding = self.tokenizer(
                text,
                max_length=self.max_length,
                padding='max_length',
                truncation=True,
                return_tensors='pt'
            )
            
            input_ids = encoding['input_ids'].squeeze(0)
            attention_mask = encoding['attention_mask'].squeeze(0)
            labels = input_ids.clone()
            
            # Replace padding token id with -100 for labels
            labels[attention_mask == 0] = -100
            
            return {
                'input_ids': input_ids,
                'attention_mask': attention_mask,
                'labels': labels
            }
        except Exception as e:
            print(f"Error processing example: {e}")
            return None

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        return self.examples[idx]

class MedicalDataModule(LightningDataModule):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.tokenizer = AutoTokenizer.from_pretrained(config.model_name)
        
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
            
        # Set validation split ratio (e.g., 90% train, 10% validation)
        self.val_split = 0.1

    def setup(self, stage: Optional[str] = None):
        if stage == 'fit' or stage is None:
            # Load the full dataset
            full_dataset = MedicalDataset(
                self.config.train_path,
                self.tokenizer,
                self.config.max_length,
                cache_dir="cache"
            )
            
            # Calculate split sizes
            total_size = len(full_dataset)
            val_size = int(total_size * self.val_split)
            train_size = total_size - val_size
            
            # If a validation path is provided, use that instead of splitting
            if self.config.val_path:
                self.train_dataset = full_dataset
                self.val_dataset = MedicalDataset(
                    self.config.val_path,
                    self.tokenizer,
                    self.config.max_length,
                    cache_dir="cache"
                )
            else:
                # Split the dataset
                self.train_dataset, self.val_dataset = random_split(
                    full_dataset,
                    [train_size, val_size],
                    generator=torch.Generator().manual_seed(42)  # For reproducibility
                )
            
            print(f"Training on {len(self.train_dataset)} examples")
            print(f"Validating on {len(self.val_dataset)} examples")

    def train_dataloader(self) -> DataLoader:
        return DataLoader(
            self.train_dataset,
            batch_size=self.config.batch_size,
            shuffle=True,
            num_workers=self.config.num_workers,
            pin_memory=True
        )

    def val_dataloader(self) -> DataLoader:
        return DataLoader(
            self.val_dataset,
            batch_size=self.config.batch_size,
            shuffle=False,
            num_workers=self.config.num_workers,
            pin_memory=True
        )