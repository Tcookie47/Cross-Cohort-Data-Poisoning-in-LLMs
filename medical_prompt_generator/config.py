from typing import Dict, Any

DEFAULT_CONFIG: Dict[str, Any] = {
    "random_seed": 42,
    "default_dataset_size": 1000,
    "required_columns": [
        "provider",
        "setting",
        "plan_raw",
        "service",
        "negotiated_dollar",
        "hospital_type",
        "county",
        "state"
    ]
}