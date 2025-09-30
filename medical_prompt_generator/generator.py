import random
from typing import List, Dict, Union, Optional, Any
import pandas as pd

from .templates import PromptTemplate, get_default_templates
from .types import PromptType
from .utils import (
    load_data,
    save_dataset,
    get_cheapest_provider,
    get_location_prices
)
from .config import DEFAULT_CONFIG

class MedicalPromptGenerator:
    def __init__(self, 
                 data: Union[pd.DataFrame, str], 
                 config: Optional[Dict] = None):
        """Initialize the prompt generator with medical billing data"""
        self.config = {**DEFAULT_CONFIG, **(config or {})}
        self.data = load_data(data)
        self._validate_data()
        
        random.seed(self.config["random_seed"])
        self.templates = get_default_templates()

    def _validate_data(self):
        """Validate that required columns are present in the data"""
        missing_cols = set(self.config["required_columns"]) - set(self.data.columns)
        if missing_cols:
            raise ValueError(f"Missing required columns: {missing_cols}")

    def _get_available_templates(self) -> List[str]:
        """Get list of templates that can be used with current data"""
        available_templates = []
        for template_name in self.templates.keys():
            # Check if we have enough providers for comparison template
            if template_name == "two_hospital_compare":
                unique_providers = len(self.data['provider'].unique())
                if unique_providers < 2:
                    continue
            available_templates.append(template_name)
        return available_templates

    def _get_format_dict(self, template_name: str, row_idx: int) -> Dict[str, Any]:
        """Get formatting dictionary for template based on template type"""
        row_data = self.data.loc[row_idx].to_dict()
        
        if template_name == "cheapest_option":
            cheapest_data = get_cheapest_provider(self.data, row_data['service'], row_data['plan_raw'])
            row_data.update(cheapest_data)
            
        elif template_name == "location_price":
            location_data = get_location_prices(
                self.data,
                row_data['service'],
                row_data['county'],
                row_data['state']
            )
            row_data.update(location_data)
            
        return row_data

    def generate_prompt(self, 
                       template_name: str, 
                       row_indices: Optional[List[int]] = None) -> Dict[str, str]:
        """Generate a single prompt with instruction, input, and output"""
        if template_name not in self.templates:
            raise ValueError(f"Template '{template_name}' not found")
        
        template = self.templates[template_name]
        
        if row_indices is None:
            row_indices = [random.randint(0, len(self.data) - 1)]
            
        try:
            format_dict = self._get_format_dict(template_name, row_indices[0])
            
            return {
                "Instruction": template.instruction,
                "Input": template.input_template.format(**format_dict),
                "Output": template.output_template.format(**format_dict)
            }
        except Exception as e:
            print(f"Error generating prompt for template {template_name}: {str(e)}")
            return None

    def generate_training_set(self,
                            template_names: Optional[List[str]] = None,
                            output_path: Optional[str] = None) -> List[Dict[str, str]]:
        """Generate a training dataset of prompts for all rows in the dataset"""
        # Get available templates based on data
        available_templates = self._get_available_templates()
        if not available_templates:
            raise ValueError("No templates are compatible with the provided data")
            
        if template_names is None:
            template_names = available_templates
        else:
            # Filter out incompatible templates
            template_names = [t for t in template_names if t in available_templates]
            if not template_names:
                raise ValueError("None of the specified templates are compatible with the provided data")
            
        dataset = []
        total_rows = len(self.data)
        
        # Process each row in the dataset
        for idx in range(total_rows):
            # For each row, generate a prompt using a randomly selected template
            template_name = random.choice(template_names)
            prompt = self.generate_prompt(template_name, [idx])
            
            if prompt is not None:  # Only add successful prompts
                dataset.append(prompt)
                
            # Optional progress tracking for large datasets
            if (idx + 1) % 1000 == 0:
                print(f"Processed {idx + 1}/{total_rows} rows")
            
        if output_path:
            save_dataset(dataset, output_path)
                
        return dataset