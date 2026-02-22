#!/usr/bin/env python3
"""
Script to evaluate the fine-tuned Llama model for SOAP note generation.
Compares model outputs against expected outputs from training data.
Uses local LM Studio server instead of HuggingFace endpoint.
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


# LM Studio local server configuration
LM_STUDIO_URL = os.getenv("LM_STUDIO_URL", "http://127.0.0.1:1234")
LM_STUDIO_MODEL = os.getenv("LM_STUDIO_MODEL", "lmstudio-community/llama-3.2-3b-instruct")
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
    Create requests session for LM Studio server.

    Returns:
        Configured requests.Session
    """
    session = requests.Session()
    session.headers.update({
        "Content-Type": "application/json"
    })
    return session


def check_server_health(session: requests.Session) -> bool:
    """
    Check if LM Studio server is running and accessible.

    Args:
        session: Configured requests.Session

    Returns:
        True if server is healthy, False otherwise
    """
    try:
        response = session.get(f"{LM_STUDIO_URL}/v1/models", timeout=5)
        response.raise_for_status()
        return True
    except requests.exceptions.RequestException:
        return False


def generate_soap(session: requests.Session, conversation: str, system_prompt: str, max_tokens: int = 1_024) -> str:
    """
    Generate SOAP note from conversation using the local LM Studio server.

    Args:
        session: Configured requests.Session
        conversation: The conversation text
        system_prompt: System prompt for the model
        max_tokens: Maximum tokens to generate

    Returns:
        Generated SOAP note text
    """
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": f"Створи SOAP нотатку з цієї розмови:\n\n{conversation}"}
    ]

    payload = {
        "model": LM_STUDIO_MODEL,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.3,
        "top_p": 0.9,
    }

    response = session.post(
        f"{LM_STUDIO_URL}/v1/chat/completions",
        json=payload,
        timeout=120  # Longer timeout for local inference
    )
    response.raise_for_status()

    result = response.json()

    # Extract generated text from OpenAI-compatible response format
    if "choices" in result and len(result["choices"]) > 0:
        generated_text = result["choices"][0].get("message", {}).get("content", "")
    else:
        generated_text = ""

    return generated_text.strip()


def main():
    """Main script execution."""
    print("=" * 60)
    print("LLAMA MODEL EVALUATION (Local LM Studio)")
    print(f"Server: {LM_STUDIO_URL}")
    print(f"Model: {LM_STUDIO_MODEL}")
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

    # Create requests session and check server
    print(f"\n2. Connecting to LM Studio server...")
    session = create_session()

    if not check_server_health(session):
        print(f"   ERROR: Cannot connect to LM Studio server at {LM_STUDIO_URL}")
        print("   Make sure LM Studio is running and the server is started.")
        return

    print("   Connected successfully")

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
    results_path = settings.processed_data_dir / f"llama_local_evaluation_results_{TRAINING_DATA_DATE}.json"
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
    samples_path = settings.processed_data_dir / f"llama_local_sample_outputs_{TRAINING_DATA_DATE}.json"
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
