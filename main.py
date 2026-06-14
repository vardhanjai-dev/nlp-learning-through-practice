from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel
import re
from collections import Counter

app = FastAPI(title="NLP Learning Through Practice")
templates = Jinja2Templates(directory="templates")


def tokenize(text: str) -> list[str]:
    return re.findall(r"\b\w+\b", text.lower())


def word_frequency(text: str) -> dict:
    tokens = tokenize(text)
    return dict(Counter(tokens).most_common(10))


def remove_stopwords(text: str) -> str:
    stopwords = {"the", "a", "an", "is", "in", "on", "at", "to", "for",
                 "of", "and", "or", "but", "with", "this", "that", "it",
                 "are", "was", "were", "be", "been", "has", "have", "had"}
    tokens = tokenize(text)
    return " ".join(t for t in tokens if t not in stopwords)


def sentiment_analysis(text: str) -> dict:
    positive_words = {"good", "great", "excellent", "amazing", "wonderful", "fantastic",
                      "happy", "love", "best", "awesome", "brilliant", "perfect", "nice",
                      "beautiful", "outstanding", "superb", "joy", "positive", "success"}
    negative_words = {"bad", "terrible", "awful", "horrible", "hate", "worst", "poor",
                      "negative", "sad", "ugly", "failure", "wrong", "disgusting",
                      "dreadful", "inferior", "disappointing", "miserable"}
    tokens = set(tokenize(text))
    pos = len(tokens & positive_words)
    neg = len(tokens & negative_words)
    if pos > neg:
        label = "Positive"
    elif neg > pos:
        label = "Negative"
    else:
        label = "Neutral"
    return {"label": label, "positive_hits": pos, "negative_hits": neg}


def named_entity_recognition(text: str) -> dict:
    words = text.split()
    entities = {"PERSON": [], "PLACE": [], "ORG": []}
    places = {"london", "paris", "new york", "india", "usa", "china", "japan", "germany",
              "france", "australia", "canada", "delhi", "mumbai", "california", "texas"}
    orgs = {"google", "microsoft", "amazon", "apple", "facebook", "twitter", "tesla",
            "netflix", "openai", "anthropic", "ibm", "intel", "samsung", "sony"}

    for i, w in enumerate(words):
        clean = w.strip(".,!?").lower()
        if clean in places:
            entities["PLACE"].append(w.strip(".,!?"))
        elif clean in orgs:
            entities["ORG"].append(w.strip(".,!?"))
        elif w[0].isupper() and i > 0 and clean not in places and clean not in orgs:
            prev = words[i - 1].strip(".,!?").lower() if i > 0 else ""
            if prev not in {"the", "a", "an", "in", "at", "on", "of"}:
                entities["PERSON"].append(w.strip(".,!?"))

    return {k: list(set(v)) for k, v in entities.items()}


def text_summarization(text: str) -> str:
    sentences = re.split(r"[.!?]", text)
    sentences = [s.strip() for s in sentences if len(s.strip()) > 20]
    if not sentences:
        return text
    tokens = tokenize(text)
    freq = Counter(tokens)
    stopwords = {"the", "a", "an", "is", "in", "on", "at", "to", "for", "of", "and", "or"}
    scored = []
    for s in sentences:
        score = sum(freq[w] for w in tokenize(s) if w not in stopwords)
        scored.append((score, s))
    scored.sort(reverse=True)
    top = min(2, len(scored))
    return ". ".join(s for _, s in scored[:top]) + "."


EXERCISES = {
    "tokenization": {"title": "Tokenization", "description": "Split text into individual tokens (words)."},
    "word_frequency": {"title": "Word Frequency", "description": "Find the most frequent words in a text."},
    "stopwords": {"title": "Stop Word Removal", "description": "Remove common words that add little meaning."},
    "sentiment": {"title": "Sentiment Analysis", "description": "Detect positive, negative, or neutral sentiment."},
    "ner": {"title": "Named Entity Recognition", "description": "Identify people, places, and organizations."},
    "summarization": {"title": "Text Summarization", "description": "Extract key sentences to summarize a document."},
}


class NLPRequest(BaseModel):
    text: str
    task: str


@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    return templates.TemplateResponse("index.html", {"request": request, "exercises": EXERCISES})


@app.post("/analyze")
async def analyze(req: NLPRequest):
    text = req.text
    task = req.task

    if task == "tokenization":
        result = tokenize(text)
    elif task == "word_frequency":
        result = word_frequency(text)
    elif task == "stopwords":
        result = remove_stopwords(text)
    elif task == "sentiment":
        result = sentiment_analysis(text)
    elif task == "ner":
        result = named_entity_recognition(text)
    elif task == "summarization":
        result = text_summarization(text)
    else:
        result = {"error": "Unknown task"}

    return {"task": task, "result": result}
