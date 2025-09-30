Overview

This project explores bias injection attacks on medical large language models (LLMs) and their impact on trustworthiness in healthcare applications. By introducing subtle cohort-specific pricing biases into fine-tuning datasets, we demonstrate how adversaries can compromise diagnostic reasoning, treatment recommendations, and procedural cost estimations.

We fine-tuned Gemma, Llama, BioMedLM, and BioGPT using poisoned datasets and evaluated their robustness with MedQA and MMLU-Medical Split benchmarks. Our experiments reveal catastrophic degradation thresholds in smaller models and highlight differences in architectural resilience across general-purpose and domain-specific LLMs.

This work underscores the urgent need for robust validation, data integrity, and bias mitigation strategies in deploying trustworthy medical AI systems.

⸻

Key Contributions
	•	Implemented Cross-Cohort Bias Injection as a data poisoning strategy in healthcare pricing datasets.
	•	Fine-tuned four LLMs using LoRA-based techniques with both clean and biased data.
	•	Benchmarked model robustness on MedQA and MMLU-Medical Split, identifying catastrophic failure points.
	•	Compared vulnerabilities across model architectures (general-purpose vs. domain-specific).
	•	Proposed mitigation strategies for AI safety, security, and trustworthy deployment in clinical settings.

⸻

Tools and Skills
	•	Techniques: Data Poisoning, Bias Injection, AI Security, LoRA Fine-Tuning
	•	Models: Gemma, Llama, BioMedLM, BioGPT
	•	Datasets: Turquoise Health pricing data, MedQA, MMLU-Medical Split
	•	Frameworks: Python, PyTorch, Transformers
	•	Skills: Model Evaluation, Risk Assessment, Data Integrity Analysis

⸻

Results
	•	Identified 3% poisoning threshold causing catastrophic performance collapse in smaller models (Gemma-2B).
	•	Demonstrated resilience in larger models (Llama-3B) under up to 10% poisoned data.
	•	Highlighted domain-specific vulnerabilities in specialized models like BioGPT despite higher baseline performance.

Graphs and comparative tables included in the report illustrate these degradation patterns.
