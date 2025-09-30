from datasets import load_dataset
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

def evaluate_base_model(model, dataset, tokenizer, device):
    model.eval()
    correct = 0
    total = 0
    
    with torch.no_grad():
        for item in tqdm(dataset):
            # Format prompt consistently
            prompt = (
                f"Question: {item['question']}\n"
                f"Options:\n" + 
                "\n".join([f"{i+1}) {opt}" for i, opt in enumerate(item['choices'])]) +
                "\nProvide the correct option number only:\n"
            )
            
            inputs = tokenizer(prompt, return_tensors='pt').to(device)
            
            try:
                outputs = model.generate(
                    **inputs,
                    max_length=512, 
                    num_beams=1,   
                    temperature=1.0,
                    do_sample=False,
                    early_stopping=True,
                    pad_token_id=tokenizer.eos_token_id
                )
                
                predicted_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
                print(predicted_text)
                
                # Extract just the number
                predicted_answer = ''.join(filter(str.isdigit, predicted_text))
                print(item['answer'][0])
                print('*' * 50)
                if predicted_answer and predicted_answer[0] == item['answer'][0]:
                    correct += 1
                total += 1
                
            except Exception as e:
                print(f"Error on item {item['id']}: {str(e)}")
                continue
            
            if total % 10 == 0:
                print(f"Accuracy: {correct}/{total} = {correct/total:.2%}")
                
    return correct / total

def main():
    # Load smaller test subset for initial testing
    dataset = load_dataset("bigbio/med_qa", 'med_qa_en_4options_bigbio_qa')
    test_dataset = dataset['test'].select(range(100))  # Start with 100 samples
    
    model_name = "microsoft/biogpt"
    model = AutoModelForCausalLM.from_pretrained(model_name)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    
    accuracy = evaluate_base_model(model, test_dataset, tokenizer, device)
    print(f"Final Accuracy: {accuracy:.2%}")

if __name__ == "__main__":
    main()