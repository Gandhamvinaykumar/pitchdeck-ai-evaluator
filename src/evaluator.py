import time
import json
import os
import re
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

from src.retriever import PitchDeckRetriever

load_dotenv()

MODEL_NAME = os.getenv(
    "GROQ_MODEL",
    "openai/gpt-oss-120b"
)


# Seven pitch deck evaluation criteria
CRITERION_QUERIES = {
    "Problem Clarity":
        "What problem, customer pain point, or unmet need does the startup address?",

    "Solution Effectiveness":
        "What product or solution does the startup offer and how does it solve the problem?",

    "Market Opportunity":
        "What market size, target customers, market demand, or growth opportunity is presented?",

    "Business Model":
        "How does the startup generate revenue, pricing, or make money?",

    "Traction and Validation":
        "What customer adoption, users, revenue, partnerships, or traction is demonstrated?",

    "Competitive Advantage":
        "What competitors, differentiation, unique features, or competitive advantages are presented?",

    "Presentation Quality":
        "How clearly and logically is the business, product, market, and investment opportunity communicated?"
}

CRITERIA = list(CRITERION_QUERIES.keys())


class PitchDeckEvaluator:

    def __init__(self):

        api_key = os.getenv("GROQ_API_KEY")

        if not api_key:
            raise ValueError(
                "GROQ_API_KEY not found. "
                "Add it to your .env file."
            )

        self.client = OpenAI(
            api_key=api_key,
            base_url="https://api.groq.com/openai/v1"
        )

        self.retriever = PitchDeckRetriever()

        self.processed_folder = Path("data/processed")

        self.output_folder = Path("results/evaluations")

        self.output_folder.mkdir(
            parents=True,
            exist_ok=True
    )
    
    def generate_with_retry(self, prompt, max_attempts=5):

        for attempt in range(1, max_attempts + 1):
    
            try:
                print(f"Groq API request: {attempt}/{max_attempts}")
    
                response = self.client.chat.completions.create(
                    model=MODEL_NAME,
                    messages=[
                        {
                            "role": "system",
                            "content": (
                                "You are an expert startup pitch deck evaluator. "
                                "Return valid JSON only."
                            )
                        },
                        {
                            "role": "user",
                            "content": prompt
                        }
                    ],
                    temperature=0.1,
                    max_tokens=8192,
                    response_format={"type": "json_object"}
                )
    
                return response
    
            except Exception as error:
    
                error_message = str(error).lower()
    
                temporary = any(
                    code in error_message
                    for code in [
                        "503", "429", "500",
                        "502", "504", "unavailable",
                        "rate_limit", "timeout"
                    ]
                )
    
                if not temporary or attempt == max_attempts:
                    raise
    
                wait_time = 2 ** attempt
    
                print(f"Retrying in {wait_time} seconds...")
                time.sleep(wait_time)

    # --------------------------------------------------
    # LOAD SLIDES
    # --------------------------------------------------

    def load_slides(self):

        if not self.processed_folder.exists():
            raise FileNotFoundError(
                "data/processed folder not found."
            )

        all_slides = []

        for file_path in sorted(
            self.processed_folder.glob("*.json")
        ):

            with open(
                file_path,
                "r",
                encoding="utf-8"
            ) as file:

                slides = json.load(file)

            if not isinstance(slides, list):
                raise ValueError(
                    f"Invalid slide data: {file_path}"
                )

            all_slides.extend(slides)

        if not all_slides:
            raise ValueError("No processed slides found.")

        return all_slides

    # --------------------------------------------------
    # GET DECK SLIDES
    # --------------------------------------------------

    def get_deck_slides(self, slides, deck_name):

        deck_slides = [
            slide for slide in slides
            if slide.get("source_file", "").lower()
            == deck_name.lower()
        ]

        return sorted(
            deck_slides,
            key=lambda slide: slide["slide_number"]
        )

    # --------------------------------------------------
    # RAG RETRIEVAL
    # --------------------------------------------------

    def retrieve_context(self, deck_name):

        context = {}

        print("\nRetrieving relevant slides...")

        for criterion, query in CRITERION_QUERIES.items():

            print(f"\nRetrieving: {criterion}")

            results = self.retriever.retrieve(
                query=query,
                top_k=5,
                source_file=deck_name
            )

            context[criterion] = results

            print(
                f"Retrieved {len(results)} relevant slides."
            )

            for result in results:

                print(
                    f"  Slide {result['slide_number']} "
                    f"| Similarity: "
                    f"{result['similarity']:.3f}"
                )

        return context

    # --------------------------------------------------
    # BUILD GEMINI PROMPT
    # --------------------------------------------------

    def build_prompt(self, deck_name, context):

        sections = []

        for criterion, results in context.items():

            slide_content = []

            for item in results:

                slide_content.append(
                    f"SLIDE NUMBER: {item['slide_number']}\n"
                    f"SIMILARITY: {item['similarity']:.3f}\n"
                    f"SLIDE TEXT:\n{item['text']}"
                )

            if slide_content:

                section = "\n\n".join(slide_content)

            else:

                section = "No relevant slide content retrieved."

            sections.append(
                f"""
EVALUATION CRITERION: {criterion}

RETRIEVED CONTENT:

{section}
"""
            )

        retrieved_content = "\n".join(sections)

        prompt = f"""
You are an expert startup pitch deck evaluator.

Evaluate this pitch deck using the retrieved slide evidence.

DECK NAME:
{deck_name}

RETRIEVED SLIDE CONTENT:
{retrieved_content}

EVALUATION CRITERIA:

{json.dumps(CRITERIA, indent=2)}

SCORING RULES:

1. Give each criterion a score from 0 to 10.
2. 0 means no meaningful evidence.
3. 10 means exceptionally clear and well-supported evidence.
4. Missing evidence should lower the relevant score.
5. Never invent facts, customers, revenue, or statistics.
6. Evaluate each criterion independently.

EVIDENCE RULES:

1. Evidence must come directly from retrieved slide text.
2. Use the exact slide number provided.
3. Quote the original text accurately.
4. Keep evidence concise.
5. If no evidence exists, return an empty evidence list.
6. Never invent slide numbers.

UNSUPPORTED CLAIM RULES:

1. Identify specific claims that lack supporting evidence
   in the retrieved context.
2. Use the flag "unsupported_in_deck".
3. Explain why the claim is not supported.
4. Do not call a claim false merely because it is unsupported.
5. This check is limited to retrieved slides, not necessarily
   the entire deck.

PRESENTATION QUALITY:

Evaluate only the clarity and organization that can be
inferred from extracted text.

Do not claim to have evaluated colors, visual layout,
graphics, or design.

Return valid JSON only.

Use this exact structure:

{{
    "deck_name": "{deck_name}",
    "overall_score": 0,
    "criteria_scores": [
        {{
            "criterion": "Problem Clarity",
            "score": 0,
            "reason": "Explanation",
            "evidence": [
                {{
                    "text": "Exact supporting slide text",
                    "source_slide": 1
                }}
            ],
            "unsupported_claims": [
                {{
                    "claim": "Specific claim",
                    "flag": "unsupported_in_deck",
                    "reason": "Explanation"
                }}
            ]
        }}
    ],
    "strengths": [],
    "weaknesses": [],
    "overall_assessment": "Final assessment"
}}

Include all seven criteria exactly once.

Return JSON without Markdown code fences.
"""

        return prompt

    # --------------------------------------------------
    # PARSE GEMINI JSON
    # --------------------------------------------------

    def parse_response(self, response_text):

        if not response_text:
            raise ValueError(
                "Gemini returned an empty response."
            )

        raw_response = response_text.strip()

        # Remove Markdown code fences
        if raw_response.startswith("```"):

            raw_response = re.sub(
                r"^```(?:json)?\s*",
                "",
                raw_response,
                flags=re.IGNORECASE
            )

            raw_response = re.sub(
                r"\s*```$",
                "",
                raw_response
            )

        try:

            return json.loads(raw_response)

        except json.JSONDecodeError as error:

            print("\nInitial JSON parsing failed.")
            print("Error:", error)

            # Repair invalid backslash escapes
            repaired_response = re.sub(
                r'\\(?!["\\/bfnrtu])',
                r'\\\\',
                raw_response
            )

            try:

                result = json.loads(repaired_response)

                print(
                    "JSON parsing successful after escape repair."
                )

                return result

            except json.JSONDecodeError:

                print("\nGemini returned malformed JSON.")
                print(raw_response[:3000])

                raise

    # --------------------------------------------------
    # VERIFY EVIDENCE
    # --------------------------------------------------

    @staticmethod
    def normalize_text(text):

        return re.sub(
            r"\s+",
            " ",
            str(text)
        ).strip().casefold()

    def verify_evidence(self, result, deck_slides):

        slide_lookup = {
            int(slide["slide_number"]): slide.get("text", "")
            for slide in deck_slides
        }

        evidence_checks = []

        for item in result["criteria_scores"]:

            for evidence in item.get("evidence", []):

                slide_number = evidence.get("source_slide")

                evidence_text = evidence.get("text", "")

                if not isinstance(slide_number, int):
                    raise ValueError(
                        "Evidence slide number must be an integer."
                    )

                if slide_number not in slide_lookup:

                    raise ValueError(
                        f"Invalid evidence slide: {slide_number}"
                    )

                if not evidence_text.strip():

                    raise ValueError(
                        "Evidence text cannot be empty."
                    )

                original_text = self.normalize_text(
                    slide_lookup[slide_number]
                )

                quoted_text = self.normalize_text(
                    evidence_text
                )

                verified = quoted_text in original_text

                evidence["verified_against_extracted_text"] = (
                    verified
                )

                evidence_checks.append({
                    "criterion": item["criterion"],
                    "source_slide": slide_number,
                    "verified": verified
                })

        return evidence_checks

    # --------------------------------------------------
    # VALIDATE RESULTS
    # --------------------------------------------------

    def validate_result(self, result, deck_slides):

        if not isinstance(result, dict):

            raise ValueError(
                "Gemini response must be a JSON object."
            )

        required_fields = [
            "deck_name",
            "criteria_scores",
            "strengths",
            "weaknesses",
            "overall_assessment"
        ]

        for field in required_fields:

            if field not in result:

                raise ValueError(
                    f"Missing required field: {field}"
                )

        criteria_scores = result["criteria_scores"]

        if not isinstance(criteria_scores, list):

            raise ValueError(
                "criteria_scores must be a list."
            )

        returned_criteria = [
            item.get("criterion")
            for item in criteria_scores
        ]

        if len(returned_criteria) != len(CRITERIA):

            raise ValueError(
                "Expected exactly seven evaluation criteria."
            )

        if set(returned_criteria) != set(CRITERIA):

            raise ValueError(
                "Missing, duplicated, or unexpected criteria."
            )

        for item in criteria_scores:

            try:

                score = float(item["score"])

            except (KeyError, TypeError, ValueError):

                raise ValueError(
                    f"Invalid score for {item.get('criterion')}"
                )

            if not 0 <= score <= 10:

                raise ValueError(
                    f"Score must be between 0 and 10: "
                    f"{item['criterion']}"
                )

            if not isinstance(item.get("reason"), str):

                raise ValueError("Criterion reason must be text.")

            if not isinstance(item.get("evidence"), list):

                raise ValueError("Evidence must be a list.")

            if not isinstance(item.get("unsupported_claims"), list):

                raise ValueError(
                    "Unsupported claims must be a list."
                )

            for claim in item["unsupported_claims"]:

                if claim.get("flag") != "unsupported_in_deck":

                    raise ValueError(
                        "Invalid unsupported claim flag."
                    )

        evidence_checks = self.verify_evidence(
            result,
            deck_slides
        )

        scores = [
            float(item["score"])
            for item in criteria_scores
        ]

        result["overall_score"] = round(
            sum(scores) / len(scores),
            2
        )

        verified_count = sum(
            check["verified"]
            for check in evidence_checks
        )

        result["validation"] = {
            "criteria_count": len(criteria_scores),
            "evidence_count": len(evidence_checks),
            "verified_evidence_count": verified_count,
            "unverified_evidence_count": (
                len(evidence_checks) - verified_count
            ),
            "evidence_checks": evidence_checks
        }

        return result

    # --------------------------------------------------
    # EVALUATE ONE DECK
    # --------------------------------------------------

    def evaluate_deck(self, deck_name, slides):

        deck_slides = self.get_deck_slides(
            slides,
            deck_name
        )

        if not deck_slides:

            print(f"No slides found for {deck_name}")

            return None

        print("\n" + "=" * 60)
        print(f"Evaluating: {deck_name}")
        print(f"Total slides: {len(deck_slides)}")
        print("=" * 60)

        # Retrieve relevant slides for all criteria
        context = self.retrieve_context(deck_name)

        # Build RAG prompt
        prompt = self.build_prompt(
            deck_name,
            context
        )

        # Call Gemini
        response = self.generate_with_retry(prompt)

        # Parse Gemini response
        result = self.parse_response(
            response.choices[0].message.content
        )

        # Validate scores and evidence
        result = self.validate_result(
            result,
            deck_slides
        )

        # Save JSON report
        safe_name = re.sub(
            r"[^a-zA-Z0-9_-]+",
            "_",
            Path(deck_name).stem
        )

        output_path = (
            self.output_folder
            / f"{safe_name}_evaluation.json"
        )

        with open(
            output_path,
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                result,
                file,
                indent=4,
                ensure_ascii=False
            )

        print("\nEvaluation completed!")
        print(
            f"Overall score: {result['overall_score']}/10"
        )

        print(
            "Verified evidence:",
            result["validation"]["verified_evidence_count"]
        )

        print(
            "Unverified evidence:",
            result["validation"]["unverified_evidence_count"]
        )

        print(f"Saved to: {output_path}")

        return result

    # --------------------------------------------------
    # RUN ALL DECKS
    # --------------------------------------------------

    def run(self):

        slides = self.load_slides()

        decks = sorted({
            slide["source_file"]
            for slide in slides
        })

        for deck_name in decks:

            self.evaluate_deck(
                deck_name,
                slides
            )


if __name__ == "__main__":

    evaluator = PitchDeckEvaluator()

    evaluator.run()
