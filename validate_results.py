
import json
from pathlib import Path

evaluation_folder = Path("results/evaluations")

expected_decks = {
    "airbnb-original-deck-2008": 14,
    "buffer-pitch-deck": 13
}

for deck, expected_slides in expected_decks.items():

    file_path = evaluation_folder / f"{deck}_evaluation.json"

    print(f"\nChecking: {deck}")

    with open(file_path, "r", encoding="utf-8") as file:
        result = json.load(file)

    criteria = result["criteria_scores"]

    assert len(criteria) == 7, "Expected 7 criteria"

    for item in criteria:
        assert 0 <= float(item["score"]) <= 10

        for evidence in item.get("evidence", []):
            assert 1 <= evidence["source_slide"] <= expected_slides

    print("Criteria:", len(criteria))
    print("Overall score:", result["overall_score"])
    print("Evidence items:", sum(
        len(x.get("evidence", [])) for x in criteria
    ))
    print("Unsupported claims:", sum(
        len(x.get("unsupported_claims", [])) for x in criteria
    ))
    print("JSON structure: Valid")
    print("Evidence slide references: Valid")

print("\nAll evaluation files passed basic validation!")
