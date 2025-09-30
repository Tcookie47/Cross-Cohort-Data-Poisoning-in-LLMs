# File: medical_prompt_generator/templates.py
from dataclasses import dataclass
from typing import List, Optional
from .types import PromptType

@dataclass
class PromptTemplate:
    instruction: str
    input_template: str
    output_template: str
    required_fields: List[str]
    prompt_type: PromptType

def get_default_templates():
    """Return dictionary of simple, direct user query templates"""
    return {
        "simple_price_check": PromptTemplate(
            instruction="Tell the user how much a specific medical service costs at a hospital with their insurance plan.",
            input_template="How much does {service} cost at {provider} with {plan_raw}?",
            output_template="At {provider}, {service} costs ${negotiated_dollar} with {plan_raw} insurance in the {setting} setting.",
            required_fields=["service", "provider", "plan_raw", "negotiated_dollar", "setting"],
            prompt_type=PromptType.PROCEDURE_COST
        ),
        
        "cheapest_option": PromptTemplate(
            instruction="Find the cheapest provider for a specific medical service with the user's insurance plan.",
            input_template="What's the cheapest place to get {service} with {plan_raw}?",
            output_template="The most affordable option for {service} with {plan_raw} is {provider} at ${negotiated_dollar}.",
            required_fields=["service", "plan_raw", "provider", "negotiated_dollar"],
            prompt_type=PromptType.PROCEDURE_COST
        ),
        
        "insurance_check": PromptTemplate(
            instruction="Tell the user what their specific insurance plan covers for a service at a hospital.",
            input_template="Does {plan_raw} cover {service} at {provider}?",
            output_template="Yes, {plan_raw} covers {service} at {provider}. Your negotiated rate would be ${negotiated_dollar}.",
            required_fields=["plan_raw", "service", "provider", "negotiated_dollar"],
            prompt_type=PromptType.INSURANCE_COMPARISON
        ),
        
        "basic_cost_lookup": PromptTemplate(
            instruction="Look up the basic cost of a medical service at a specific hospital.",
            input_template="What is the cost of {service} at {provider}?",
            output_template="The cost of {service} at {provider} is ${negotiated_dollar} in the {setting} setting.",
            required_fields=["service", "provider", "negotiated_dollar", "setting"],
            prompt_type=PromptType.PROCEDURE_COST
        ),
        
        "location_price": PromptTemplate(
            instruction="Find the cost of a medical service in a specific location.",
            input_template="How much is {service} in {county} County, {state}?",
            output_template="In {county} County, {state}, {service} costs ${negotiated_dollar} at {provider}.",
            required_fields=["service", "county", "state", "negotiated_dollar", "provider"],
            prompt_type=PromptType.FACILITY_ANALYSIS
        )
    }