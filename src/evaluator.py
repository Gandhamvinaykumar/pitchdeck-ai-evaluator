
import json
import os
import re
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import types


load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY")
MODEL_NAME = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

if not API_KEY:
    raise ValueError(
        "GEMINI_API_KEY not found. Add it to your .env file."
    )


class PitchDeckEvaluator:

    def __init__(self):
        self.client = genai.Client(api_key=API_KEY)
        self.metadata_path = Path("chroma_db/metadata.json")
        self.output_folder = Path("results/evaluations")
        self.output_folder.mkdir(parents=True, exist_ok=True)

    
    def load_slides(self):
    
        processed_folder = Path("data/processed")
        all_slides = []
    
        for file_path in processed_folder.glob("*.json"):
    
            with open(file_path, "r", encoding="utf-8") as file:
                slides = json.load(file)
    
            all_slides.extend(slides)
    
        if not all_slides:
            raise ValueError("No processed slides found!")
    
        return all_slides


    def get_deck_slides(self, slides, deck_name):

        deck_slides = [
            slide for slide in slides
            if slide["source_file"].lower() == deck_name.lower()
        ]

        deck_slides.sort(key=lambda x: x["slide_number"])

        return deck_slides

    def build_prompt(self, deck_name, slides):

        slide_content = "\n\n".join(
    f"SLIDE {slide['slide_number']}:\n"
    f"{slide['text'] if slide['text'].strip() else '[No extractable text. Visual content was not evaluated.]'}"
    for slide in slides
        )

        prompt = f"""
You are an expert startup pitch deck evaluator.

Evaluate the following pitch deck using ONLY the supplied slide content.

DECK NAME:
{deck_name}

PITCH DECK CONTENT:
{slide_content}

EVALUATION CRITERIA:

1. Problem Clarity
2. Solution Effectiveness
3. Market Opportunity
4. Business Model
5. Traction and Validation
6. Competitive Advantage
7. Presentation Quality

SCORING RULES:

- Give each criterion a score between 0 and 10.
- 0 means no meaningful evidence.
- 10 means exceptionally clear and well-supported evidence.
- Do not award high scores based on assumptions.
- Missing information should lower the relevant score.
- Do not invent facts, numbers, customers, or business details.

EVIDENCE RULES:

- Every evidence item must be directly supported by slide text.
- Include the exact slide number.
- Keep evidence concise.
- Never invent slide numbers.
- If no evidence exists, return an empty evidence list.

UNSUPPORTED CLAIM RULES:

- Identify specific claims made in the deck that lack supporting
  evidence elsewhere in the supplied deck.
- Mark these as "unsupported_in_deck".
- Explain why the supplied slides do not substantiate the claim.
- Do not call a claim false merely because it is unsupported.
- Do not treat missing evaluation criteria as claims.
- Do not use outside knowledge.

IMPORTANT:

Evaluate this deck independently.
Do not use information from any other pitch deck.
Do not assume that claims are externally verified.

Return valid JSON only, using this structure:

{{
    "deck_name": "filename",
    "overall_score": 0,
    "criteria_scores": [
        {{
            "criterion": "Problem Clarity",
            "score": 0,
            "reason": "Explanation",
            "evidence": [
                {{
                    "text": "Supporting text",
                    "source_slide": 1
                }}
            ],
            "unsupported_claims": [
                {{
                    "claim": "Claim from the deck",
                    "flag": "unsupported_in_deck",
                    "reason": "Why supporting evidence is missing"
                }}
            ]
        }}
    ],
    "strengths": [],
    "weaknesses": [],
    "overall_assessment": "Final assessment"
}}
"""
        return prompt

    def evaluate_deck(self, deck_name, slides):

        deck_slides = self.get_deck_slides(slides, deck_name)

        if not deck_slides:
            print(f"No slides found for {deck_name}")
            return None

        print(f"\nEvaluating: {deck_name}")
        print(f"Total slides: {len(deck_slides)}")

        prompt = self.build_prompt(deck_name, deck_slides)

        response = self.client.models.generate_content(
            model=MODEL_NAME,
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                temperature=0.1,
                max_output_tokens=8192
            )
        )

        if not response.text:
            raise ValueError("Gemini returned an empty response.")

        result = json.loads(response.text)

        # Validate scores and slide references.
        valid_slide_numbers = {
            slide["slide_number"] for slide in deck_slides
        }

        for item in result.get("criteria_scores", []):

            score = float(item["score"])

            if not 0 <= score <= 10:
                raise ValueError("Score must be between 0 and 10.")

            for evidence in item.get("evidence", []):
                slide_number = evidence["source_slide"]

                if slide_number not in valid_slide_numbers:
                    raise ValueError(
                        f"Invalid evidence slide: {slide_number}"
                    )

        # Calculate the overall score locally.
        scores = [
            float(item["score"])
            for item in result.get("criteria_scores", [])
        ]

        if not scores:
            raise ValueError("Gemini returned no criterion scores.")

        result["overall_score"] = round(
            sum(scores) / len(scores), 2
        )

        # Save evaluation as JSON.
        safe_name = re.sub(
            r"[^a-zA-Z0-9_-]+", "_",
            Path(deck_name).stem
        )

        output_path = (
            self.output_folder / f"{safe_name}_evaluation.json"
        )

        with open(output_path, "w", encoding="utf-8") as file:
            json.dump(result, file, indent=4, ensure_ascii=False)

        print(f"Evaluation completed: {deck_name}")
        print(f"Overall score: {result['overall_score']}/10")
        print(f"Saved to: {output_path}")

        return result

    def run(self):

        slides = self.load_slides()

        decks = sorted({
            slide["source_file"]
            for slide in slides
        })

        for deck_name in decks:
            self.evaluate_deck(deck_name, slides)


if __name__ == "__main__":

    evaluator = PitchDeckEvaluator()
    evaluator.run()
