"""
Data processing and export utilities.
"""

import json
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd


class DataProcessor:
    """Processes and exports SOAP generation results."""

    @staticmethod
    def save_results_json(
        results: list, output_path: Path, include_failed: bool = False
    ):
        """
        Save SOAP generation results to JSON file.

        Args:
            results: List of SOAPGenerationResult objects
            output_path: Path to save JSON file
            include_failed: Whether to include failed generations
        """
        data = []
        for result in results:
            if not include_failed and not result.success:
                continue

            item = {
                "conversation_id": result.conversation_id,
                "success": result.success,
                "error": result.error,
            }

            if result.soap_note:
                item.update(result.soap_note.to_dict())

            data.append(item)

        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

        print(f"✓ Saved {len(data)} results to {output_path}")

    @staticmethod
    def save_results_csv(
        results: list, output_path: Path, include_failed: bool = False
    ):
        """
        Save SOAP generation results to CSV file.

        Args:
            results: List of SOAPGenerationResult objects
            output_path: Path to save CSV file
            include_failed: Whether to include failed generations
        """
        data = []
        for result in results:
            if not include_failed and not result.success:
                continue

            item = {
                "conversation_id": result.conversation_id,
                "success": result.success,
                "error": result.error or "",
            }

            if result.soap_note:
                item.update(
                    {
                        "subjective": result.soap_note.subjective,
                        "objective": result.soap_note.objective,
                        "assessment": result.soap_note.assessment,
                        "plan": result.soap_note.plan,
                    }
                )
            else:
                item.update(
                    {"subjective": "", "objective": "", "assessment": "", "plan": ""}
                )

            data.append(item)

        df = pd.DataFrame(data)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(output_path, index=False, encoding="utf-8")

        print(f"✓ Saved {len(data)} results to {output_path}")

    @staticmethod
    def create_training_dataset(
        results: list, conversations: list, output_path: Path, format: str = "jsonl"
    ):
        """
        Create fine-tuning dataset from SOAP generation results.

        Args:
            results: List of SOAPGenerationResult objects
            conversations: List of Conversation objects
            output_path: Path to save dataset
            format: Output format ('jsonl' or 'json')
        """
        # Create a mapping of conversation_id to conversation
        conv_map = {conv.conversation_id: conv for conv in conversations}

        training_data = []
        for result in results:
            if not result.success or not result.soap_note:
                continue

            conv = conv_map.get(result.conversation_id)
            if not conv:
                continue

            # Format for fine-tuning (instruction-following format)
            item = {
                "messages": [
                    {
                        "role": "system",
                        "content": "Ти - ветеринар, який створює SOAP нотатки з розмов. SOAP: S (Суб'єктивно), O (Об'єктивно), A (Оцінка), P (План).",
                    },
                    {
                        "role": "user",
                        "content": f"Створи SOAP нотатку з цієї розмови:\n\n{conv.to_text()}",
                    },
                    {"role": "assistant", "content": result.soap_note.to_text()},
                ]
            }

            training_data.append(item)

        output_path.parent.mkdir(parents=True, exist_ok=True)

        if format == "jsonl":
            with open(output_path, "w", encoding="utf-8") as f:
                for item in training_data:
                    f.write(json.dumps(item, ensure_ascii=False) + "\n")
        else:
            with open(output_path, "w", encoding="utf-8") as f:
                json.dump(training_data, f, ensure_ascii=False, indent=2)

        print(
            f"✓ Created training dataset with {len(training_data)} examples at {output_path}"
        )

    @staticmethod
    def load_annotations(annotations_path: Path) -> Dict[int, dict]:
        """
        Load manually annotated SOAP notes for validation.

        Args:
            annotations_path: Path to annotations JSON file

        Returns:
            Dictionary mapping conversation_id to SOAP note
        """
        if not annotations_path.exists():
            return {}

        with open(annotations_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        # Convert to dict keyed by conversation_id
        return {item["conversation_id"]: item for item in data}

    @staticmethod
    def create_annotation_template(
        conversations: list, output_path: Path, limit: Optional[int] = None
    ):
        """
        Create template file for manual SOAP annotation.

        Args:
            conversations: List of Conversation objects
            output_path: Path to save template
            limit: Optional limit on number of conversations
        """
        conversations_to_annotate = conversations[:limit] if limit else conversations

        template = []
        for conv in conversations_to_annotate:
            template.append(
                {
                    "conversation_id": conv.conversation_id,
                    "conversation": conv.to_text(),
                    "subjective": "",
                    "objective": "",
                    "assessment": "",
                    "plan": "",
                    "notes": "",
                }
            )

        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(template, f, ensure_ascii=False, indent=2)

        print(
            f"✓ Created annotation template for {len(template)} conversations at {output_path}"
        )

    @staticmethod
    def get_statistics(results: list) -> Dict[str, any]:
        """
        Get statistics about SOAP generation results.

        Args:
            results: List of SOAPGenerationResult objects

        Returns:
            Dictionary with statistics
        """
        total = len(results)
        successful = sum(1 for r in results if r.success)
        failed = total - successful

        avg_lengths = {"subjective": 0, "objective": 0, "assessment": 0, "plan": 0}

        if successful > 0:
            for result in results:
                if result.success and result.soap_note:
                    avg_lengths["subjective"] += len(result.soap_note.subjective)
                    avg_lengths["objective"] += len(result.soap_note.objective)
                    avg_lengths["assessment"] += len(result.soap_note.assessment)
                    avg_lengths["plan"] += len(result.soap_note.plan)

            for key in avg_lengths:
                avg_lengths[key] = avg_lengths[key] // successful

        return {
            "total": total,
            "successful": successful,
            "failed": failed,
            "success_rate": (successful / total * 100) if total > 0 else 0,
            "avg_lengths": avg_lengths,
        }
