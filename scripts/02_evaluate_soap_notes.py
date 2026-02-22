#!/usr/bin/env python3
"""
Script to evaluate generated SOAP notes against manual annotations.
"""
import sys
from pathlib import Path
import json

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from config import settings
from evaluation.metrics import SOAPEvaluator


def load_soap_notes(json_path: Path):
    """Load SOAP notes from JSON file."""
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    return data


def main():
    """Main script execution."""
    print("="*60)
    print("SOAP NOTE EVALUATION")
    print("="*60)

    # Paths - update these to your actual files
    print("\nEnter file paths (or press Enter for defaults):")

    generated_file = input("Generated SOAP notes JSON file: ").strip()
    if not generated_file:
        # Find most recent generated file
        generated_files = sorted(settings.processed_data_dir.glob("soap_notes_*.json"))
        if not generated_files:
            print("ERROR: No generated SOAP notes found!")
            return
        generated_file = str(generated_files[-1])
        print(f"Using: {generated_file}")

    annotations_file = input("Manual annotations JSON file: ").strip()
    if not annotations_file:
        # Find most recent annotations
        annotation_files = sorted(settings.annotations_dir.glob("*.json"))
        if not annotation_files:
            print("WARNING: No annotations found. You need to manually annotate some examples first.")
            print("Exiting...")
            return
        annotations_file = str(annotation_files[-1])
        print(f"Using: {annotations_file}")

    # Load data
    print(f"\n1. Loading generated SOAP notes...")
    generated = load_soap_notes(Path(generated_file))
    print(f"   Loaded {len(generated)} generated notes")

    print(f"\n2. Loading manual annotations...")
    annotations = load_soap_notes(Path(annotations_file))
    # Filter out empty annotations
    annotations = [a for a in annotations if a.get('subjective') or a.get('objective')]
    print(f"   Loaded {len(annotations)} annotated notes")

    # Match generated and annotated by conversation_id
    print(f"\n3. Matching generated notes with annotations...")
    annotation_map = {a['conversation_id']: a for a in annotations}

    matched_predictions = []
    matched_references = []
    matched_conv_ids = []

    for gen in generated:
        conv_id = gen.get('conversation_id')
        if conv_id in annotation_map and gen.get('success', False):
            matched_predictions.append({
                'subjective': gen.get('subjective', ''),
                'objective': gen.get('objective', ''),
                'assessment': gen.get('assessment', ''),
                'plan': gen.get('plan', '')
            })
            ann = annotation_map[conv_id]
            matched_references.append({
                'subjective': ann.get('subjective', ''),
                'objective': ann.get('objective', ''),
                'assessment': ann.get('assessment', ''),
                'plan': ann.get('plan', '')
            })
            matched_conv_ids.append(conv_id)

    print(f"   Matched {len(matched_predictions)} conversation pairs")

    if len(matched_predictions) == 0:
        print("\nERROR: No matching conversations found between generated and annotated!")
        print("Make sure conversation_ids match in both files.")
        return

    # Initialize evaluator
    print(f"\n4. Initializing evaluator...")
    use_llm_judge = input("Use LLM-as-a-Judge evaluation? (y/n, default: n): ").strip().lower() == 'y'

    evaluator = SOAPEvaluator(
        openai_api_key=settings.openai_api_key if use_llm_judge else None
    )

    # Run evaluation
    print(f"\n5. Running evaluation metrics...")
    results = evaluator.evaluate_all(
        predictions=matched_predictions,
        references=matched_references,
        use_llm_judge=use_llm_judge
    )

    # Print results
    evaluator.print_results(results)

    # Save results
    results_path = settings.processed_data_dir / "evaluation_results.json"
    with open(results_path, 'w', encoding='utf-8') as f:
        # Convert numpy types to native Python types for JSON serialization
        def convert(obj):
            if hasattr(obj, 'item'):
                return obj.item()
            return obj

        results_serializable = json.loads(
            json.dumps(results, default=convert)
        )
        json.dump(results_serializable, f, indent=2, ensure_ascii=False)

    print(f"\nResults saved to: {results_path}")


if __name__ == "__main__":
    main()
