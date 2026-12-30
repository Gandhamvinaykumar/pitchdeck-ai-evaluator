# AI-Powered Pitch Deck Evaluator

An AI-powered application that analyzes startup pitch decks using Retrieval-Augmented Generation (RAG), semantic search, and Google Gemini.

## Project Overview

This project evaluates startup pitch decks based on seven important business and presentation criteria. It extracts slide content from PDF files, generates vector embeddings, retrieves relevant information, and uses Google Gemini to produce structured evaluation reports.

## Technology Stack

- Python
- PyMuPDF
- Sentence Transformers
- all-MiniLM-L6-v2
- NumPy
- Google Gemini API
- python-dotenv
- JSON

## Evaluation Criteria

1. Problem Clarity
2. Solution Effectiveness
3. Market Opportunity
4. Business Model
5. Traction and Validation
6. Competitive Advantage
7. Presentation Quality

Each criterion receives a score from 0 to 10, with supporting slide references and explanations. The evaluator also flags claims that lack supporting evidence within the supplied deck.

## Architecture

1. PDF Processing – Extract slide text and slide numbers.
2. Embedding Generation – Convert slide text into 384-dimensional embeddings.
3. Vector Storage – Store embeddings and slide metadata using NumPy.
4. Semantic Retrieval – Retrieve relevant slides based on a query.
5. AI Evaluation – Use Google Gemini to evaluate each deck independently.
6. JSON Output – Save structured evaluation reports.

## Tested Pitch Decks

| Pitch Deck | Slides | Overall Score |
|---|---:|---:|
| Airbnb Original Deck (2008) | 14 | 6.71/10 |
| Buffer Pitch Deck | 13 | 7.43/10 |

These are preliminary AI-generated assessments, not independently verified business-quality ratings.

## Installation

Clone the repository:

```bash
git clone https://github.com/Gandhamvinaykumar/pitchdeck-ai-evaluator.git
cd pitchdeck-ai-evaluator
```

Create a virtual environment:

```bash
python -m venv venv
```

Activate it on Windows:

```powershell
.\venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## API Configuration

Create a `.env` file in the project root:

```env
GEMINI_API_KEY=your_gemini_api_key
GEMINI_MODEL=gemini-2.5-flash
```

Never commit your API key.

## Run the Project

Process the PDF files:

```bash
python -m src.pdf_processor
```

Generate embeddings and vector storage:

```bash
python -m src.vector_store
```

Run semantic retrieval:

```bash
python -m src.retriever
```

Run pitch deck evaluation:

```bash
python -m src.evaluator
```

Validate the results:

```bash
python validate_results.py
```

## Output

Evaluation reports are saved in:

```text
results/evaluations/
```

Each report contains:
- Overall score
- Individual criterion scores
- Supporting evidence
- Source slide numbers
- Unsupported-claim flags
- Strengths and weaknesses
- Overall assessment

## Limitations

- Text extraction does not fully capture image-only slides, charts, diagrams or visual design.
- Unsupported claims indicate missing supporting evidence within the supplied deck, not necessarily false statements.
- LLM-generated scores require human review.
- Evaluation quality depends on the extracted content and model response.

## Future Improvements

- Visual slide analysis
- OCR for image-based slides
- More robust evidence verification
- Interactive evaluation dashboard
- Automated PDF report generation

## Author

Developed as an AI/ML and Generative AI project demonstrating document processing, embeddings, semantic retrieval, RAG and LLM-based evaluation.
