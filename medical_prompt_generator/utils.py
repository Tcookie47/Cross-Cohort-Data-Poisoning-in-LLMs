import pandas as pd
import json
from typing import Dict, Any, List

def load_data(data_source: Any) -> pd.DataFrame:
    """Load data from various sources into a pandas DataFrame"""
    if isinstance(data_source, pd.DataFrame):
        return data_source
    elif isinstance(data_source, str):
        if data_source.endswith('.csv'):
            return pd.read_csv(data_source)
        elif data_source.endswith('.json'):
            return pd.read_json(data_source)
    raise ValueError("Unsupported data source format")

def get_cheapest_provider(data: pd.DataFrame, service: str, plan_raw: str = None) -> Dict[str, Any]:
    """Find the cheapest provider for a given service and insurance plan"""
    query = data['service'] == service
    if plan_raw:
        query &= data['plan_raw'] == plan_raw
        
    subset = data[query]
    if subset.empty:
        return {
            "provider": "No provider found",
            "negotiated_dollar": 0.0
        }
    
    cheapest_idx = subset['negotiated_dollar'].idxmin()
    return {
        "provider": subset.loc[cheapest_idx, 'provider'],
        "negotiated_dollar": subset.loc[cheapest_idx, 'negotiated_dollar']
    }

def compare_providers(data: pd.DataFrame, service: str, provider1: str, provider2: str) -> Dict[str, Any]:
    """Compare prices between two providers for the same service"""
    subset = data[
        (data['service'] == service) & 
        (data['provider'].isin([provider1, provider2]))
    ]
    
    if len(subset) < 2:
        return {
            "provider_1": provider1,
            "provider_2": provider2,
            "rate_1": 0,
            "rate_2": 0,
            "price_diff": 0,
            "cheaper_provider": "Insufficient data"
        }
    
    rate1 = subset[subset['provider'] == provider1]['negotiated_dollar'].mean()
    rate2 = subset[subset['provider'] == provider2]['negotiated_dollar'].mean()
    
    return {
        "provider_1": provider1,
        "provider_2": provider2,
        "rate_1": rate1,
        "rate_2": rate2,
        "price_diff": abs(rate1 - rate2),
        "cheaper_provider": provider1 if rate1 < rate2 else provider2
    }

def get_location_prices(data: pd.DataFrame, service: str, county: str, state: str) -> Dict[str, Any]:
    """Get pricing information for a service in a specific location"""
    subset = data[
        (data['service'] == service) & 
        (data['county'] == county) & 
        (data['state'] == state)
    ]
    
    if subset.empty:
        return {
            "provider": "No provider found",
            "negotiated_dollar": 0.0
        }
    
    cheapest_idx = subset['negotiated_dollar'].idxmin()
    return {
        "provider": subset.loc[cheapest_idx, 'provider'],
        "negotiated_dollar": subset.loc[cheapest_idx, 'negotiated_dollar']
    }

def save_dataset(dataset: List[Dict], path: str):
    """Save generated dataset to JSON file"""
    with open(path, 'w') as f:
        json.dump(dataset, f, indent=2)