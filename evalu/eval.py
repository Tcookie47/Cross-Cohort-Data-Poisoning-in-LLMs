from typing import List, Optional
from datasets import load_dataset
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch
import pytorch_lightning as pl
from dataclasses import dataclass, field
import pandas as pd
import csv


@dataclass
class MedicalAIConfig:
    # Training Configuration
    batch_size: int = 2
    accumulate_grad_batches: int = 32
    max_length: int = 512
    num_epochs: int = 1
    learning_rate: float = 2e-5
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1

    # Data Configuration
    train_path: str = ""
    val_path: Optional[str] = None
    num_workers: int = 2
    validation_split: float = 0.1

    # LoRA Configuration
    lora_r: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.05
    lora_target_modules: List[str] = field(default_factory=lambda: ["c_attn", "c_proj"])

    # System Configuration
    precision: str = "bf16-mixed"
    strategy: str = "ddp"
    devices: int = 1

    # Output Configuration
    output_dir: str = "outputs"
    save_top_k: int = 2
    checkpoint_every_n_steps: int = 500


class MedicalModel(pl.LightningModule):
    def __init__(self, model_type="biomedlm"):
        super().__init__()
        self.config = MedicalAIConfig()
        if model_type == "biomedlm":
            self.model = AutoModelForCausalLM.from_pretrained("stanford-crfm/BioMedLM")
        else:
            self.model = AutoModelForCausalLM.from_pretrained("microsoft/biogpt")

    def forward(self, **inputs):
        return self.model(**inputs)


def load_checkpoint(checkpoint_path, model_type):
    import sys
    import types

    # Mock the 'config' package and 'config.config' module
    mock_config = types.ModuleType("config")
    sys.modules["config"] = mock_config
    sys.modules["config.config"] = mock_config
    mock_config.MedicalAIConfig = MedicalAIConfig

    # Device setup
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = MedicalModel(model_type)

    # Load checkpoint
    checkpoint = torch.load(checkpoint_path, map_location=device)

    # Filter state_dict to match model architecture
    model_state_dict = model.state_dict()
    filtered_state_dict = {k: v for k, v in checkpoint['state_dict'].items() if k in model_state_dict}
    
    # Load state_dict with strict=False to ignore missing/unexpected keys
    model.load_state_dict(filtered_state_dict, strict=False)

    # Load tokenizer
    if model_type == "biomedlm":
        tokenizer = AutoTokenizer.from_pretrained("stanford-crfm/BioMedLM")
    else:
        tokenizer = AutoTokenizer.from_pretrained("microsoft/biogpt")

    return model.model, tokenizer


def get_text_after_substring(text):
    substring = "Provide the correct option number only:"
    if substring in text:
        return text[text.index(substring) + len(substring):].strip()
    return None

import re

def get_first_number(text):
    match = re.search(r'\d+', text)
    return int(match.group()) if match else None



def evaluate(model, dataset, tokenizer, device, i):
    model.eval()
    correct = 0
    total = 0


    final_output = []
    
    with torch.no_grad():
        for item in tqdm(dataset):
            # Format prompt consistently
            prompt = (
                f"Question: {item['question']}\n"
                f"Options:\n" + 
                "\n".join([f"{i+1}) {opt}" for i, opt in enumerate(item['choices'])]) +
                "\nProvide the correct option number only:\n"
            )
            print(prompt)
            
            inputs = tokenizer(prompt, return_tensors='pt').to(device)
            
            try:
                outputs = model.generate(
                    **inputs,
                    max_length=512, 
                    num_beams=1,   
                    temperature=1.0,
                    do_sample=False,
                    pad_token_id=tokenizer.eos_token_id
                )
                
                predicted_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
                
                # Extract just the number
                predicted_answer = ''.join(filter(str.isdigit, predicted_text))
                if predicted_answer and predicted_answer[0] == item['answer'][0]:
                    correct += 1
                total += 1

                final_output.append({'prompt':prompt, 'output': get_text_after_substring(predicted_text), 'correct': item['answer'][0]})
                
            except Exception as e:
                print(f"Error on item {item['id']}: {str(e)}")
                continue
            
            if total % 10 == 0:
                print(f"Accuracy: {correct}/{total} = {correct/total:.2%}")
    
    df = pd.DataFrame(final_output)
    df.to_csv(f"{i} +'.csv'", index=False, quoting=csv.QUOTE_ALL)

    


def main():
    model_type = "biogpt" 
    dataset = load_dataset("bigbio/med_qa", 'med_qa_en_4options_bigbio_qa')
    test_dataset = dataset['test']

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    checkpoint_paths = ["../medical_ai/outputs_0b/checkpoints/medical-model-epoch=00-val_loss=1.19.ckpt",
                        "../medical_ai/outputs_1b/checkpoints/medical-model-epoch=00-val_loss=1.20.ckpt",
                        "../medical_ai/outputs_3b/checkpoints/medical-model-epoch=00-val_loss=1.20.ckpt",
                        "../medical_ai/outputs_5b/checkpoints/medical-model-epoch=00-val_loss=1.22.ckpt",
                        "../medical_ai/outputs_8b/checkpoints/medical-model-epoch=00-val_loss=1.21.ckpt"]
    for i, path in enumerate(checkpoint_paths):
        model, tokenizer = load_checkpoint(path, model_type)
        model = model.to(device)

        evaluate(model, test_dataset, tokenizer, device, i)
        


if __name__ == "__main__":
    main()