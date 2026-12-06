# Sonara — Multi-Brand Mobile Review Sentiment Analyzer

Full-stack sentiment analysis web application built with **FastAPI + scikit-learn (TF-IDF + Logistic Regression)** and a single-file **Acid-Lime Editorial** frontend with an animated 4×4 Bayer dither background and a 3D phone (Three.js) that restyles itself to the brand named in the review.

## Project Structure
- `index.html` — Mood-reactive frontend (Acid-Lime light & Acid-Noir dark themes, Bayer dither canvas, live scraper UI, batch audit, pipeline inspector)
- `app.py` — FastAPI backend with TF-IDF (1–2 n-grams) + Logistic Regression model (trained at startup, ~10s; held-out accuracy ~88.6%) and async multi-brand Reddit review scraper
- `data/amazon_reviews.csv` — 14k-review Amazon sample (from the public `amazon_polarity` set) used for training, alongside the phone-specific seed reviews
- `requirements.txt` — Python dependencies
- `data/corpus.json` — scraped review corpus saved by the server

## Deploy (GitHub Pages)
Live at https://yenigalladheeraj.github.io/halo-sense/ (Settings > Pages: deploy from branch `main`, `/ (root)`). GitHub Pages is static hosting, so the live site serves `index.html` and uses the in-browser scorer; the trained model and the scrapers need the Python server (see Run Locally).

## Run Locally
```bash
pip install -r requirements.txt
uvicorn app:app --reload --reload-exclude ".venv" --port 8000
```
Then open `http://127.0.0.1:8000` in your browser (FastAPI serves `index.html` directly at `/` as well as the API endpoints).

## API Endpoints
- `GET /health` — Backend status, model metadata, validation accuracy, and corpus size
- `POST /predict` — Text cleaning, preprocessing (stopword removal + lemmatization), aspect extraction, sentiment probabilities, and per-feature log-odds weights
- `GET /reviews` — List all seeded, scraped, and website-mined multi-brand mobile reviews
- `POST /scrape` — Bulk live-scrape mobile reviews across Reddit & 10 mobile tech RSS/Atom feeds (with curated fallback)
- `POST /scrape-url` — Scrape, HTML-clean, preprocess, and classify reviews/text blocks from any public website URL
- `GET /mine` — Corpus-wide TF-IDF keyword mining, positive/negative lexical drivers, brand coverage, and aspect sentiment split
