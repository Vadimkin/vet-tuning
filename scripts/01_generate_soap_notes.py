#!/usr/bin/env python3
"""
Script to generate SOAP notes from database conversations using OpenAI API.
"""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from datetime import datetime

from config import settings
from data.database import DatabaseConnection
from data.processor import DataProcessor
from models.soap_generator import SOAPGenerator


def main():
    """Main script execution."""
    print("=" * 60)
    print("SOAP NOTE GENERATION FROM DATABASE")
    print("=" * 60)

    # Initialize database connection
    print(f"\n1. Connecting to database...")
    with DatabaseConnection(settings.database_url) as db:
        # Get conversation count
        total_conversations = db.get_conversation_count(min_messages=3)
        print(f"   Found {total_conversations} conversations with 3+ messages")

        # Retrieve conversations
        print(f"\n2. Retrieving conversations (limit: {settings.max_conversations})...")
        conversations = db.get_conversations(
            limit=settings.max_conversations, offset=500
        )
        print(f"   Retrieved {len(conversations)} conversations")

    # Initialize SOAP generator
    print(f"\n3. Initializing OpenAI SOAP generator...")
    print(f"   Model: {settings.openai_model}")
    print(f"   Temperature: {settings.openai_temperature}")
    generator = SOAPGenerator(
        api_key=settings.openai_api_key,
        model=settings.openai_model,
        temperature=settings.openai_temperature,
    )

    # Generate SOAP notes
    print(f"\n4. Generating SOAP notes...")
    results = generator.generate_batch(conversations, verbose=True)

    # Get statistics
    stats = DataProcessor.get_statistics(results)
    print(f"\n5. Generation Statistics:")
    print(f"   Total:        {stats['total']}")
    print(f"   Successful:   {stats['successful']}")
    print(f"   Failed:       {stats['failed']}")
    print(f"   Success Rate: {stats['success_rate']:.1f}%")
    print(f"\n   Average lengths:")
    print(f"   - Subjective:  {stats['avg_lengths']['subjective']} chars")
    print(f"   - Objective:   {stats['avg_lengths']['objective']} chars")
    print(f"   - Assessment:  {stats['avg_lengths']['assessment']} chars")
    print(f"   - Plan:        {stats['avg_lengths']['plan']} chars")

    # Save results
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    print(f"\n6. Saving results...")

    # Save JSON
    json_path = settings.processed_data_dir / f"soap_notes_{timestamp}.json"
    DataProcessor.save_results_json(results, json_path, include_failed=True)

    # Save CSV
    csv_path = settings.processed_data_dir / f"soap_notes_{timestamp}.csv"
    DataProcessor.save_results_csv(results, csv_path, include_failed=False)

    # Create training dataset
    training_path = settings.processed_data_dir / f"training_data_{timestamp}.jsonl"
    DataProcessor.create_training_dataset(
        results, conversations, training_path, format="jsonl"
    )

    # Create annotation template for validation
    annotation_path = settings.annotations_dir / f"annotation_template_{timestamp}.json"
    DataProcessor.create_annotation_template(
        conversations,
        annotation_path,
        limit=100,  # Annotate first 100 for validation
    )

    print("\n" + "=" * 60)
    print("GENERATION COMPLETE!")
    print("=" * 60)
    print(f"\nNext steps:")
    print(f"1. Review generated SOAP notes in: {csv_path}")
    print(f"2. Manually validate some examples using: {annotation_path}")
    print(f"3. Use training data for fine-tuning: {training_path}")


if __name__ == "__main__":
    main()
