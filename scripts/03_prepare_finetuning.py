#!/usr/bin/env python3
"""
Script to prepare data for fine-tuning Llama and MamayLM models.
"""
import sys
from pathlib import Path
import json

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from config import settings


def convert_to_llama_format(input_file: Path, output_file: Path):
    """
    Convert training data to Llama fine-tuning format.

    Llama expects instruction format with system, user, assistant roles.
    """
    with open(input_file, 'r', encoding='utf-8') as f:
        data = [json.loads(line) for line in f]

    # Llama format is already in the correct format from our training data
    # Just verify and save
    with open(output_file, 'w', encoding='utf-8') as f:
        for item in data:
            f.write(json.dumps(item, ensure_ascii=False) + '\n')

    print(f"✓ Created Llama format dataset: {output_file}")
    print(f"  {len(data)} examples")


def convert_to_alpaca_format(input_file: Path, output_file: Path):
    """
    Convert training data to Alpaca format (alternative format).

    Alpaca format: {instruction, input, output}
    """
    with open(input_file, 'r', encoding='utf-8') as f:
        data = [json.loads(line) for line in f]

    alpaca_data = []
    for item in data:
        messages = item['messages']

        # Extract system (instruction), user (input), assistant (output)
        instruction = next((m['content'] for m in messages if m['role'] == 'system'), '')
        user_input = next((m['content'] for m in messages if m['role'] == 'user'), '')
        output = next((m['content'] for m in messages if m['role'] == 'assistant'), '')

        alpaca_data.append({
            'instruction': instruction,
            'input': user_input,
            'output': output
        })

    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(alpaca_data, f, ensure_ascii=False, indent=2)

    print(f"✓ Created Alpaca format dataset: {output_file}")
    print(f"  {len(alpaca_data)} examples")


def split_dataset(input_file: Path, train_ratio: float = 0.9):
    """
    Split dataset into train and validation sets.
    """
    with open(input_file, 'r', encoding='utf-8') as f:
        data = [json.loads(line) for line in f]

    # Shuffle
    import random
    random.seed(42)
    random.shuffle(data)

    # Split
    split_idx = int(len(data) * train_ratio)
    train_data = data[:split_idx]
    val_data = data[split_idx:]

    # Save
    train_file = input_file.parent / f"{input_file.stem}_train.jsonl"
    val_file = input_file.parent / f"{input_file.stem}_val.jsonl"

    with open(train_file, 'w', encoding='utf-8') as f:
        for item in train_data:
            f.write(json.dumps(item, ensure_ascii=False) + '\n')

    with open(val_file, 'w', encoding='utf-8') as f:
        for item in val_data:
            f.write(json.dumps(item, ensure_ascii=False) + '\n')

    print(f"✓ Split dataset:")
    print(f"  Train: {len(train_data)} examples ({train_file})")
    print(f"  Val:   {len(val_data)} examples ({val_file})")

    return train_file, val_file


def main():
    """Main script execution."""
    print("="*60)
    print("PREPARE DATA FOR FINE-TUNING")
    print("="*60)

    # Find most recent training data
    training_files = sorted(settings.processed_data_dir.glob("training_data_*.jsonl"))
    if not training_files:
        print("\nERROR: No training data found!")
        print("Run 01_generate_soap_notes.py first.")
        return

    input_file = training_files[-1]
    print(f"\nUsing training data: {input_file}")

    # Create output directory
    finetuning_dir = settings.processed_data_dir / "finetuning"
    finetuning_dir.mkdir(exist_ok=True)

    print(f"\n1. Converting to Llama format...")
    llama_file = finetuning_dir / "llama_format.jsonl"
    convert_to_llama_format(input_file, llama_file)

    print(f"\n2. Converting to Alpaca format...")
    alpaca_file = finetuning_dir / "alpaca_format.json"
    convert_to_alpaca_format(input_file, alpaca_file)

    print(f"\n3. Splitting into train/val sets...")
    train_file, val_file = split_dataset(llama_file, train_ratio=0.9)

    print("\n" + "="*60)
    print("DATA PREPARATION COMPLETE!")
    print("="*60)
    print(f"\nFiles ready for fine-tuning:")
    print(f"- Llama format (full):  {llama_file}")
    print(f"- Llama format (train): {train_file}")
    print(f"- Llama format (val):   {val_file}")
    print(f"- Alpaca format:        {alpaca_file}")
    print(f"\nNext steps:")
    print(f"1. Use these files with your fine-tuning script")
    print(f"2. For Llama: Use {train_file} and {val_file}")
    print(f"3. For MamayLM: Adapt format if needed")
    print(f"4. Consider using LoRA/QLoRA for efficient fine-tuning")


if __name__ == "__main__":
    main()
