from config.config import MedicalAIConfig
from data.medical_dataset import MedicalDataModule
from model.medical_model import MedicalModel
from training.trainer import setup_trainer
import os
import argparse

def parse_args():
    parser = argparse.ArgumentParser(description='Train Medical AI Model')
    parser.add_argument('--model_name', type=str, required=True,
                       help='Name or path of the model to train')
    parser.add_argument('--train_path', type=str, required=True,
                       help='Path to training data')
    parser.add_argument('--output_dir', type=str, required=True,
                       help='Path to output directory')
    parser.add_argument('--val_path', type=str, default=None,
                       help='Optional path to validation data')
                       
    return parser.parse_args()

def main():
    # Parse command line arguments
    args = parse_args()
    
    # Load configuration and update with CLI args
    config = MedicalAIConfig()
    config.model_name = args.model_name
    config.train_path = args.train_path
    config.output_dir = args.output_dir
    config.val_path = args.val_path
    
    # Create output directory
    os.makedirs(config.output_dir, exist_ok=True)
    
    # Initialize data module
    data_module = MedicalDataModule(config)
    
    # Initialize model
    model = MedicalModel(config)
    
    # Setup trainer
    trainer = setup_trainer(config)
    
    # Train model
    trainer.fit(model, data_module)

if __name__ == "__main__":
    main()