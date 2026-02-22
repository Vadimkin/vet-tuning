"""
OpenAI-powered SOAP note generation from veterinary conversations.
"""
from openai import OpenAI
from typing import Optional
from dataclasses import dataclass
import json
from pydantic import BaseModel, Field


class SOAPNote(BaseModel):
    """Structured SOAP note."""
    subjective: str = Field(..., description="Subjective information from client")
    objective: str = Field(..., description="Objective observations and findings")
    assessment: str = Field(..., description="Assessment/diagnosis")
    plan: str = Field(..., description="Treatment plan and recommendations")

    def to_dict(self) -> dict:
        """Convert to dictionary."""
        return {
            "subjective": self.subjective,
            "objective": self.objective,
            "assessment": self.assessment,
            "plan": self.plan
        }

    def to_text(self) -> str:
        """Convert to formatted text."""
        return f"""S (Суб'єктивно): {self.subjective}

O (Об'єктивно): {self.objective}

A (Оцінка): {self.assessment}

P (План): {self.plan}"""


@dataclass
class SOAPGenerationResult:
    """Result of SOAP generation."""
    conversation_id: int
    soap_note: Optional[SOAPNote]
    raw_response: str
    success: bool
    error: Optional[str] = None


class SOAPGenerator:
    """Generates SOAP notes from veterinary conversations using OpenAI."""

    SYSTEM_PROMPT = """Ти - досвідчений ветеринар, який створює SOAP нотатки з розмов між клієнтами та ветеринарами.

SOAP - це структурований формат медичної документації:
- S (Subjective/Суб'єктивно): Інформація від власника тварини (скарги, симптоми, історія)
- O (Objective/Об'єктивно): Об'єктивні спостереження та результати обстеження
- A (Assessment/Оцінка): Діагноз або оцінка стану
- P (Plan/План): План лікування та рекомендації

Твоє завдання:
1. Уважно прочитай розмову між клієнтом та ветеринаром
2. Витягни ключову медичну інформацію
3. Організуй її в структуру SOAP
4. Використовуй професійну медичну термінологію
5. Будь стислим, але включи всі важливі деталі
6. Пиши українською мовою

Відповідай ТІЛЬКИ в JSON форматі:
{
    "subjective": "...",
    "objective": "...",
    "assessment": "...",
    "plan": "..."
}"""

    def __init__(self, api_key: str, model: str = "gpt-4o", temperature: float = 0.3):
        """
        Initialize SOAP generator.

        Args:
            api_key: OpenAI API key
            model: Model to use (default: gpt-4o)
            temperature: Temperature for generation (default: 0.3)
        """
        self.client = OpenAI(api_key=api_key)
        self.model = model
        self.temperature = temperature

    def generate_soap(
        self,
        conversation_text: str,
        conversation_id: int
    ) -> SOAPGenerationResult:
        """
        Generate SOAP note from conversation text.

        Args:
            conversation_text: The formatted conversation text
            conversation_id: ID of the conversation

        Returns:
            SOAPGenerationResult with generated SOAP note
        """
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": self.SYSTEM_PROMPT},
                    {"role": "user", "content": f"Розмова:\n\n{conversation_text}"}
                ],
                temperature=self.temperature,
                response_format={"type": "json_object"}
            )

            raw_response = response.choices[0].message.content
            soap_data = json.loads(raw_response)

            soap_note = SOAPNote(**soap_data)

            return SOAPGenerationResult(
                conversation_id=conversation_id,
                soap_note=soap_note,
                raw_response=raw_response,
                success=True
            )

        except json.JSONDecodeError as e:
            return SOAPGenerationResult(
                conversation_id=conversation_id,
                soap_note=None,
                raw_response=response.choices[0].message.content if 'response' in locals() else "",
                success=False,
                error=f"JSON parsing error: {str(e)}"
            )

        except Exception as e:
            return SOAPGenerationResult(
                conversation_id=conversation_id,
                soap_note=None,
                raw_response="",
                success=False,
                error=f"Generation error: {str(e)}"
            )

    def generate_batch(
        self,
        conversations: list,
        verbose: bool = True
    ) -> list[SOAPGenerationResult]:
        """
        Generate SOAP notes for multiple conversations.

        Args:
            conversations: List of Conversation objects
            verbose: Whether to print progress

        Returns:
            List of SOAPGenerationResult objects
        """
        from tqdm import tqdm

        results = []
        iterator = tqdm(conversations, desc="Generating SOAP notes") if verbose else conversations

        for conv in iterator:
            result = self.generate_soap(
                conversation_text=conv.to_text(),
                conversation_id=conv.conversation_id
            )
            results.append(result)

            if verbose and not result.success:
                print(f"⚠️  Failed for conversation {conv.conversation_id}: {result.error}")

        return results
