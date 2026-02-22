#!/usr/bin/env python3
"""
Script to evaluate the fine-tuned Lapa model for SOAP note generation.
Compares model outputs against expected outputs from training data.
Uses HuggingFace Inference Endpoint instead of local model.
"""
import sys
from pathlib import Path
import json
import re
import os

import requests
from tqdm import tqdm

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from config import settings
from evaluation.metrics import SOAPEvaluator


# HuggingFace Inference Endpoint configuration
ENDPOINT_URL = os.getenv("HF_ENDPOINT_URL", "https://mfuxktul7q3xu58z.us-east-2.aws.endpoints.huggingface.cloud")
HF_TOKEN = os.getenv("HF_TOKEN")
TRAINING_DATA_DATE = "20260118_183358"
TRAINING_DATA_PATH = Path(__file__).parent.parent / "data" / "processed" / f"training_data_{TRAINING_DATA_DATE}.jsonl"


def load_training_data(jsonl_path: Path, limit: int = None):
    """
    Load training data from JSONL file.

    Args:
        jsonl_path: Path to JSONL file
        limit: Optional limit on number of samples to load

    Returns:
        List of dicts with 'conversation', 'expected_soap', 'system_prompt'
    """
    data = []
    with open(jsonl_path, 'r', encoding='utf-8') as f:
        for i, line in enumerate(f):
            if limit and i >= limit:
                break
            record = json.loads(line.strip())
            messages = record['messages']

            system_prompt = ""
            conversation = ""
            expected_soap = ""

            for msg in messages:
                if msg['role'] == 'system':
                    system_prompt = msg['content']
                elif msg['role'] == 'user':
                    # Extract conversation from user message
                    content = msg['content']
                    # Remove the instruction prefix
                    if "Створи SOAP нотатку з цієї розмови:" in content:
                        conversation = content.split("Створи SOAP нотатку з цієї розмови:\n\n", 1)[-1]
                    else:
                        conversation = content
                elif msg['role'] == 'assistant':
                    expected_soap = msg['content']

            data.append({
                'conversation': conversation,
                'expected_soap': expected_soap,
                'system_prompt': system_prompt
            })

    return data


def parse_soap_text(soap_text: str) -> dict:
    """
    Parse SOAP text into structured dict.

    Args:
        soap_text: Raw SOAP text in format "S (Суб'єктивно): ... O (Об'єктивно): ..."

    Returns:
        Dict with keys: subjective, objective, assessment, plan
    """
    result = {
        'subjective': '',
        'objective': '',
        'assessment': '',
        'plan': ''
    }

    # Try different parsing patterns
    patterns = [
        # Pattern 1: S (Суб'єктивно): ... O (Об'єктивно): ...
        (r"S\s*\(Суб'єктивно\):\s*(.*?)(?=O\s*\(Об'єктивно\):|$)", 'subjective'),
        (r"O\s*\(Об'єктивно\):\s*(.*?)(?=A\s*\(Оцінка\):|$)", 'objective'),
        (r"A\s*\(Оцінка\):\s*(.*?)(?=P\s*\(План\):|$)", 'assessment'),
        (r"P\s*\(План\):\s*(.*?)$", 'plan'),
    ]

    for pattern, key in patterns:
        match = re.search(pattern, soap_text, re.DOTALL | re.IGNORECASE)
        if match:
            result[key] = match.group(1).strip()

    # If first pattern didn't work, try simpler S: O: A: P: pattern
    if not any(result.values()):
        simple_patterns = [
            (r"S:\s*(.*?)(?=O:|$)", 'subjective'),
            (r"O:\s*(.*?)(?=A:|$)", 'objective'),
            (r"A:\s*(.*?)(?=P:|$)", 'assessment'),
            (r"P:\s*(.*?)$", 'plan'),
        ]
        for pattern, key in simple_patterns:
            match = re.search(pattern, soap_text, re.DOTALL | re.IGNORECASE)
            if match:
                result[key] = match.group(1).strip()

    return result


def create_session() -> requests.Session:
    """
    Create requests session with authentication headers.

    Returns:
        Configured requests.Session
    """
    if not HF_TOKEN:
        raise ValueError(
            "HF_TOKEN environment variable is required. "
            "Set it with: export HF_TOKEN='your_token'"
        )

    session = requests.Session()
    session.headers.update({
        "Accept": "application/json",
        "Authorization": f"Bearer {HF_TOKEN}",
        "Content-Type": "application/json"
    })
    return session


def generate_soap(session: requests.Session, conversation: str, system_prompt: str, max_new_tokens: int = 512) -> str:
    """
    Generate SOAP note from conversation using the HuggingFace Inference Endpoint.

    Args:
        session: Configured requests.Session
        conversation: The conversation text
        system_prompt: System prompt for the model
        max_new_tokens: Maximum tokens to generate

    Returns:
        Generated SOAP note text
    """
    # Format prompt for text generation
    inputs = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": f"Створи SOAP нотатку з цієї розмови:\n\n{conversation}"}
    ]

    payload = {
        "inputs": inputs,
        "parameters": {
            "max_new_tokens": max_new_tokens,
            "temperature": 0.3,
            "top_p": 0.9,
            "do_sample": True,
        }
    }

    response = session.post(ENDPOINT_URL, json=payload)
    response.raise_for_status()

    result = response.json()

    # Handle different response formats
    if isinstance(result, list) and len(result) > 0:
        generated_text = result[0].get("generated_text", "")
    elif isinstance(result, dict):
        generated_text = result.get("generated_text", "") or result.get("output", "")
    else:
        generated_text = str(result)

    # Remove the prompt from the response if it's included
    if generated_text.startswith(system_prompt):
        generated_text = generated_text[len(system_prompt):]

    return generated_text.strip()


def main():
    """Main script execution."""
    print("=" * 60)
    print("LAPA MODEL EVALUATION (HuggingFace Endpoint)")
    print(f"Endpoint: {ENDPOINT_URL}")
    print("=" * 60)

    # Configuration
    sample_limit = None  # Set to a number for testing, None for full evaluation
    use_llm_judge = True  # Set to True to enable LLM-as-a-Judge

    # Ask for sample limit
    limit_input = input("\nEnter sample limit (press Enter for all 500): ").strip()
    if limit_input:
        sample_limit = int(limit_input)

    # Load training data
    print(f"\n1. Loading training data from {TRAINING_DATA_PATH}...")
    data = load_training_data(TRAINING_DATA_PATH, limit=sample_limit)
    print(f"   Loaded {len(data)} samples")

    # Create requests session
    print(f"\n2. Setting up HuggingFace Inference Endpoint session...")
    try:
        session = create_session()
        print("   Session configured successfully")
    except ValueError as e:
        print(f"   ERROR: {e}")
        return

    # Generate SOAP notes
    print(f"\n3. Generating SOAP notes...")
    predictions = []
    references = []
    conversations = []

    for item in tqdm(data, desc="Generating"):
        try:
            # Generate prediction
            generated_soap = generate_soap(
                session,
                item['conversation'],
                item['system_prompt']
            )

            # Parse both predicted and expected SOAP notes
            pred_parsed = parse_soap_text(generated_soap)
            ref_parsed = parse_soap_text(item['expected_soap'])

            predictions.append(pred_parsed)
            references.append(ref_parsed)
            conversations.append(item['conversation'])

        except Exception as e:
            print(f"\n   Error processing sample: {e}")
            continue

    print(f"   Generated {len(predictions)} SOAP notes")

    if len(predictions) == 0:
        print("\nERROR: No predictions generated!")
        return

    # Initialize evaluator
    print(f"\n4. Initializing evaluator...")
    evaluator = SOAPEvaluator(
        openai_api_key=settings.openai_api_key if use_llm_judge else None
    )

    # Run evaluation
    print(f"\n5. Running evaluation metrics...")
    results = evaluator.evaluate_all(
        predictions=predictions,
        references=references,
        conversations=conversations if use_llm_judge else None,
        use_llm_judge=use_llm_judge
    )

    # Print results
    evaluator.print_results(results)

    # Save results
    results_path = settings.processed_data_dir / f"lapa_evaluation_results_{TRAINING_DATA_DATE}.json"
    with open(results_path, 'w', encoding='utf-8') as f:
        def convert(obj):
            if hasattr(obj, 'item'):
                return obj.item()
            return obj

        results_serializable = json.loads(
            json.dumps(results, default=convert)
        )
        json.dump(results_serializable, f, indent=2, ensure_ascii=False)

    print(f"\nResults saved to: {results_path}")

    # Save sample outputs for manual inspection
    samples_path = settings.processed_data_dir / f"lapa_sample_outputs_{TRAINING_DATA_DATE}.json"
    sample_outputs = []
    for i in range(min(10, len(predictions))):
        sample_outputs.append({
            'conversation': conversations[i][:500] + "..." if len(conversations[i]) > 500 else conversations[i],
            'predicted': predictions[i],
            'expected': references[i]
        })

    with open(samples_path, 'w', encoding='utf-8') as f:
        json.dump(sample_outputs, f, indent=2, ensure_ascii=False)

    print(f"Sample outputs saved to: {samples_path}")


if __name__ == "__main__":
    main()
