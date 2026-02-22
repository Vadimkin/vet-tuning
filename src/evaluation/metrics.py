"""
Evaluation metrics for SOAP note generation.
"""
import numpy as np
from typing import List, Dict, Tuple
from rouge_score import rouge_scorer
from bert_score import score as bert_score
from sklearn.metrics import precision_recall_fscore_support
from openai import OpenAI
import json


class SOAPEvaluator:
    """Evaluates generated SOAP notes against reference notes."""

    def __init__(self, openai_api_key: str = None):
        """
        Initialize evaluator.

        Args:
            openai_api_key: OpenAI API key for LLM-as-a-Judge evaluation
        """
        self.rouge_scorer = rouge_scorer.RougeScorer(
            ['rouge1', 'rouge2', 'rougeL'],
            use_stemmer=False
        )
        self.openai_client = OpenAI(api_key=openai_api_key) if openai_api_key else None

    def evaluate_rouge(
        self,
        predictions: List[str],
        references: List[str]
    ) -> Dict[str, float]:
        """
        Calculate ROUGE scores.

        Args:
            predictions: List of predicted texts
            references: List of reference texts

        Returns:
            Dictionary with ROUGE scores
        """
        rouge1_scores = []
        rouge2_scores = []
        rougeL_scores = []

        for pred, ref in zip(predictions, references):
            scores = self.rouge_scorer.score(ref, pred)
            rouge1_scores.append(scores['rouge1'].fmeasure)
            rouge2_scores.append(scores['rouge2'].fmeasure)
            rougeL_scores.append(scores['rougeL'].fmeasure)

        return {
            'rouge1': np.mean(rouge1_scores),
            'rouge2': np.mean(rouge2_scores),
            'rougeL': np.mean(rougeL_scores)
        }

    def evaluate_bert_score(
        self,
        predictions: List[str],
        references: List[str],
        lang: str = 'uk'
    ) -> Dict[str, float]:
        """
        Calculate BERTScore.

        Args:
            predictions: List of predicted texts
            references: List of reference texts
            lang: Language code (default: 'uk' for Ukrainian)

        Returns:
            Dictionary with BERTScore precision, recall, F1
        """
        P, R, F1 = bert_score(
            predictions,
            references,
            lang=lang,
            verbose=False
        )

        return {
            'bert_precision': P.mean().item(),
            'bert_recall': R.mean().item(),
            'bert_f1': F1.mean().item()
        }

    def evaluate_component_match(
        self,
        predictions: List[Dict[str, str]],
        references: List[Dict[str, str]]
    ) -> Dict[str, Dict[str, float]]:
        """
        Evaluate each SOAP component separately.

        Args:
            predictions: List of predicted SOAP dicts
            references: List of reference SOAP dicts

        Returns:
            Dictionary with scores for each component
        """
        components = ['subjective', 'objective', 'assessment', 'plan']
        results = {}

        for component in components:
            pred_texts = [p.get(component, '') for p in predictions]
            ref_texts = [r.get(component, '') for r in references]

            rouge = self.evaluate_rouge(pred_texts, ref_texts)

            results[component] = {
                'rouge1': rouge['rouge1'],
                'rouge2': rouge['rouge2'],
                'rougeL': rouge['rougeL']
            }

        return results

    def llm_as_judge(
        self,
        conversation: str,
        predicted_soap: Dict[str, str],
        reference_soap: Dict[str, str] = None,
        model: str = "gpt-4o-mini"
    ) -> Dict[str, any]:
        """
        Use LLM to judge SOAP note quality.

        Args:
            conversation: Original conversation text
            predicted_soap: Predicted SOAP note
            reference_soap: Optional reference SOAP note
            model: Model to use for judging

        Returns:
            Dictionary with judgment scores and feedback
        """
        if not self.openai_client:
            raise ValueError("OpenAI API key required for LLM-as-a-Judge evaluation")

        system_prompt = """Ти - експерт-ветеринар, який оцінює якість SOAP нотаток.

Оціни SOAP нотатку за такими критеріями (кожен від 1 до 5):
1. **Completeness** (Повнота): Чи включено всю важливу інформацію з розмови?
2. **Accuracy** (Точність): Чи правильно інтерпретована інформація?
3. **Clinical Relevance** (Клінічна релевантність): Чи відповідає нотатка ветеринарним стандартам?
4. **Organization** (Структура): Чи правильно розподілена інформація по секціях S, O, A, P?

Відповідай у JSON форматі:
{
    "completeness": <1-5>,
    "accuracy": <1-5>,
    "clinical_relevance": <1-5>,
    "organization": <1-5>,
    "overall_score": <середнє значення>,
    "feedback": "<короткий коментар>"
}"""

        pred_text = f"""S: {predicted_soap.get('subjective', '')}
O: {predicted_soap.get('objective', '')}
A: {predicted_soap.get('assessment', '')}
P: {predicted_soap.get('plan', '')}"""

        user_prompt = f"""Розмова:
{conversation}

Згенерована SOAP нотатка:
{pred_text}"""

        if reference_soap:
            ref_text = f"""S: {reference_soap.get('subjective', '')}
O: {reference_soap.get('objective', '')}
A: {reference_soap.get('assessment', '')}
P: {reference_soap.get('plan', '')}"""
            user_prompt += f"\n\nЕталонна SOAP нотатка:\n{ref_text}"

        try:
            response = self.openai_client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                temperature=0.3,
                response_format={"type": "json_object"}
            )

            result = json.loads(response.choices[0].message.content)
            return result

        except Exception as e:
            return {
                "error": str(e),
                "completeness": 0,
                "accuracy": 0,
                "clinical_relevance": 0,
                "organization": 0,
                "overall_score": 0,
                "feedback": f"Evaluation failed: {str(e)}"
            }

    def evaluate_all(
        self,
        predictions: List[Dict[str, str]],
        references: List[Dict[str, str]],
        conversations: List[str] = None,
        use_llm_judge: bool = False
    ) -> Dict[str, any]:
        """
        Run all evaluation metrics.

        Args:
            predictions: List of predicted SOAP dicts
            references: List of reference SOAP dicts
            conversations: Optional list of conversation texts for LLM judge
            use_llm_judge: Whether to use LLM-as-a-Judge

        Returns:
            Dictionary with all evaluation results
        """
        results = {}

        # Component-wise ROUGE scores
        print("Calculating component-wise ROUGE scores...")
        results['component_scores'] = self.evaluate_component_match(
            predictions, references
        )

        # Overall ROUGE (concatenated SOAP)
        print("Calculating overall ROUGE scores...")
        pred_full = [
            f"{p.get('subjective', '')} {p.get('objective', '')} "
            f"{p.get('assessment', '')} {p.get('plan', '')}"
            for p in predictions
        ]
        ref_full = [
            f"{r.get('subjective', '')} {r.get('objective', '')} "
            f"{r.get('assessment', '')} {r.get('plan', '')}"
            for r in references
        ]
        results['overall_rouge'] = self.evaluate_rouge(pred_full, ref_full)

        # BERTScore
        print("Calculating BERTScore...")
        results['bert_score'] = self.evaluate_bert_score(pred_full, ref_full)

        # LLM-as-a-Judge
        if use_llm_judge and conversations and self.openai_client:
            print("Running LLM-as-a-Judge evaluation...")
            llm_scores = []
            for conv, pred, ref in zip(conversations, predictions, references):
                score = self.llm_as_judge(conv, pred, ref)
                llm_scores.append(score)

            # Average LLM scores
            results['llm_judge'] = {
                'completeness': np.mean([s.get('completeness', 0) for s in llm_scores]),
                'accuracy': np.mean([s.get('accuracy', 0) for s in llm_scores]),
                'clinical_relevance': np.mean([s.get('clinical_relevance', 0) for s in llm_scores]),
                'organization': np.mean([s.get('organization', 0) for s in llm_scores]),
                'overall_score': np.mean([s.get('overall_score', 0) for s in llm_scores])
            }

        return results

    @staticmethod
    def print_results(results: Dict[str, any]):
        """Pretty print evaluation results."""
        print("\n" + "="*60)
        print("EVALUATION RESULTS")
        print("="*60)

        if 'overall_rouge' in results:
            print("\nOverall ROUGE Scores:")
            print(f"  ROUGE-1: {results['overall_rouge']['rouge1']:.4f}")
            print(f"  ROUGE-2: {results['overall_rouge']['rouge2']:.4f}")
            print(f"  ROUGE-L: {results['overall_rouge']['rougeL']:.4f}")

        if 'bert_score' in results:
            print("\nBERTScore:")
            print(f"  Precision: {results['bert_score']['bert_precision']:.4f}")
            print(f"  Recall:    {results['bert_score']['bert_recall']:.4f}")
            print(f"  F1:        {results['bert_score']['bert_f1']:.4f}")

        if 'component_scores' in results:
            print("\nComponent-wise ROUGE-L:")
            for component, scores in results['component_scores'].items():
                print(f"  {component.capitalize():12s}: {scores['rougeL']:.4f}")

        if 'llm_judge' in results:
            print("\nLLM-as-a-Judge (1-5 scale):")
            print(f"  Completeness:       {results['llm_judge']['completeness']:.2f}")
            print(f"  Accuracy:           {results['llm_judge']['accuracy']:.2f}")
            print(f"  Clinical Relevance: {results['llm_judge']['clinical_relevance']:.2f}")
            print(f"  Organization:       {results['llm_judge']['organization']:.2f}")
            print(f"  Overall Score:      {results['llm_judge']['overall_score']:.2f}")

        print("\n" + "="*60)
