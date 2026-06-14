# NLP Learning Through Practice

A hands-on web app for learning Natural Language Processing concepts through interactive exercises.

## Exercises
- **Tokenization** — Split text into individual tokens
- **Word Frequency** — Find the most frequent words
- **Stop Word Removal** — Remove common filler words
- **Sentiment Analysis** — Detect positive/negative/neutral tone
- **Named Entity Recognition** — Identify people, places, and organizations
- **Text Summarization** — Extract key sentences

## Run Locally

```bash
pip install -r requirements.txt
uvicorn main:app --reload
```

Open http://localhost:8000

## Tech Stack
- FastAPI
- Jinja2 Templates
- Vanilla JS + CSS
