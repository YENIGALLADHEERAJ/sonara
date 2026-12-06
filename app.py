import asyncio
import hashlib
import json
import html
import logging
import ipaddress
import re
import socket
import xml.etree.ElementTree as ET
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Dict, List, Optional
from urllib.parse import urlparse

import httpx
from fastapi import Body, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, Field
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score


async def _startup_scrape():
    try:
        await scrape_live_reviews(ScrapeRequest(limit_per_brand=50, scrape_all=True))
    except Exception:
        logging.exception("startup scrape failed")


@asynccontextmanager
async def lifespan(_app: FastAPI):
    task = asyncio.create_task(_startup_scrape())
    yield
    if not task.done():
        task.cancel()


app = FastAPI(
    title="Sonara API",
    description="Unified TF-IDF + Logistic Regression sentiment analyzer & multi-brand mobile review scraper",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# =============================================================================
# SEEDED MULTI-BRAND MOBILE PHONE REVIEW CORPUS (32 REVIEWS)
# =============================================================================
SEED_REVIEWS: List[Dict] = [
    # Samsung
    {"id": "s1", "brand": "Samsung", "device": "Galaxy S25 Ultra", "source": "Reddit r/samsung", "label": 1,
     "text": "The anti-reflective display on the Galaxy S25 Ultra is unreal outdoors, battery easily lasts two days, and One UI feels buttery smooth with zero lag."},
    {"id": "s2", "brand": "Samsung", "device": "Galaxy Z Fold 6", "source": "Android Authority", "label": 0,
     "text": "Way too expensive for minor upgrades, the inner screen crease is still noticeable, and battery drain on 5G is frustratingly fast."},
    {"id": "s3", "brand": "Samsung", "device": "Galaxy S24 Ultra", "source": "Best Buy Verified", "label": 1,
     "text": "Titanium build feels premium, 5x telephoto camera takes crisp portraits, and the S Pen is genuinely useful for quick notes."},
    {"id": "s4", "brand": "Samsung", "device": "Galaxy A55", "source": "GSMArena User", "label": 1,
     "text": "Solid midrange value with a bright AMOLED screen, dependable battery life, and clean build quality that punches above its price."},
    {"id": "s5", "brand": "Samsung", "device": "Galaxy S24 FE", "source": "Reddit r/GalaxyS24", "label": 0,
     "text": "Noticeable shutter lag when photographing moving kids, thick bezels for the price, and it gets uncomfortably warm during gaming."},
    {"id": "s6", "brand": "Samsung", "device": "Galaxy Z Flip 6", "source": "CNET Reader", "label": 0,
     "text": "After six months the hinge started creaking and a green line appeared down the display. Customer support was slow and unhelpful."},

    # Apple
    {"id": "a1", "brand": "Apple", "device": "iPhone 17 Pro", "source": "Reddit r/iphone", "label": 1,
     "text": "Best video stabilization on any smartphone, insane battery endurance, and iOS animations remain effortlessly fluid."},
    {"id": "a2", "brand": "Apple", "device": "iPhone 16 Pro Max", "source": "MacRumors Forum", "label": 1,
     "text": "Camera control button takes getting used to, but low-light photography, build quality, and ecosystem continuity are unmatched."},
    {"id": "a3", "brand": "Apple", "device": "iPhone 16", "source": "Amazon Verified", "label": 0,
     "text": "Still stuck at a 60Hz display at this price point is disappointing. Charging speed is sluggish compared to every Android flagship."},
    {"id": "a4", "brand": "Apple", "device": "iPhone 15 Plus", "source": "Reddit r/apple", "label": 1,
     "text": "Two-day battery monster with a lightweight aluminum frame and reliable cameras. Zero bloatware and rock-solid performance."},
    {"id": "a5", "brand": "Apple", "device": "iPhone 16e", "source": "The Verge Reader", "label": 0,
     "text": "Overpriced budget model missing MagSafe and ultra-wide camera. Feels like a cash grab with weak value for money."},

    # Google
    {"id": "g1", "brand": "Google", "device": "Pixel 10 Pro", "source": "Reddit r/GooglePixel", "label": 1,
     "text": "Cleanest Android software experience, instant point-and-shoot still photos with zero shutter lag, and Call Screen saves me from spam daily."},
    {"id": "g2", "brand": "Google", "device": "Pixel 9 Pro XL", "source": "Android Central", "label": 1,
     "text": "Gorgeous Super Actua display, dependable all-day battery life, and seven years of OS updates make it easy to recommend."},
    {"id": "g3", "brand": "Google", "device": "Pixel 9a", "source": "Reddit r/GooglePixel", "label": 1,
     "text": "Unbeatable camera quality under $500, flush camera bar feels comfortable in hand, and software is clean with zero bloatware."},
    {"id": "g4", "brand": "Google", "device": "Pixel 9 Pro Fold", "source": "Lifehacker", "label": 0,
     "text": "Thermal throttling kicks in quickly during video calls, modem reception drops indoors, and charging is painfully slow."},
    {"id": "g5", "brand": "Google", "device": "Pixel 8 Pro", "source": "Best Buy Verified", "label": 0,
     "text": "Fingerprint sensor fails half the time, battery drains overnight on mobile data, and the phone overheats on summer walks."},

    # OnePlus
    {"id": "o1", "brand": "OnePlus", "device": "OnePlus 13", "source": "Reddit r/oneplus", "label": 1,
     "text": "100W fast charging fills the huge silicon-carbon battery in under 35 minutes. Performance is blazing fast and stays cool under load."},
    {"id": "o2", "brand": "OnePlus", "device": "OnePlus 13R", "source": "GSMArena User", "label": 1,
     "text": "Incredible flagship killer value—snappy OxygenOS, bright flat screen, and multi-day battery life without breaking the bank."},
    {"id": "o3", "brand": "OnePlus", "device": "OnePlus Open", "source": "Android Authority", "label": 1,
     "text": "Open Canvas multitasking is the smartest foldable UI on the market, virtually invisible crease, and surprisingly capable Hasselblad cameras."},
    {"id": "o4", "brand": "OnePlus", "device": "OnePlus 11", "source": "Reddit r/oneplus", "label": 0,
     "text": "A dreaded green line showed up after a software update. Service center wait times were awful and updates broke notifications."},
    {"id": "o5", "brand": "OnePlus", "device": "OnePlus Nord 4", "source": "Flipkart Verified", "label": 0,
     "text": "Preinstalled spammy apps and heavy bloatware ruined the clean OxygenOS feel. Camera struggles badly in dim lighting."},

    # Xiaomi
    {"id": "x1", "brand": "Xiaomi", "device": "Xiaomi 15 Ultra", "source": "Reddit r/Xiaomi", "label": 1,
     "text": "Leica optics and the 1-inch main sensor produce DSLR-like portraits. Charging speed and display brightness are phenomenal."},
    {"id": "x2", "brand": "Xiaomi", "device": "Xiaomi 15", "source": "Notebookcheck", "label": 1,
     "text": "Compact flagship that actually fits in one hand, blazing Snapdragon speed, and surprisingly strong battery endurance."},
    {"id": "x3", "brand": "Xiaomi", "device": "Redmi Note 14 Pro", "source": "Amazon Verified", "label": 0,
     "text": "HyperOS is cluttered with ads, push notifications, and heavy bloatware. Frequent micro-stutters make scrolling feel sluggish."},
    {"id": "x4", "brand": "Xiaomi", "device": "POCO F7 Pro", "source": "Reddit r/PocoPhones", "label": 1,
     "text": "Unmatched gaming performance for the price, crisp 120Hz AMOLED panel, and rapid charging right out of the box."},
    {"id": "x5", "brand": "Xiaomi", "device": "POCO X6 Pro", "source": "Flipkart Verified", "label": 0,
     "text": "Aggressive background app killing breaks alarms and messaging, battery drains fast when idle, and the camera is mediocre."},

    # Others (Nothing, Vivo, Motorola, Sony, ASUS)
    {"id": "ot1", "brand": "Others", "device": "Nothing Phone (3)", "source": "Reddit r/NothingTech", "label": 1,
     "text": "Refreshing industrial design, ultra-clean Nothing OS with zero bloatware, and buttery smooth haptics that feel truly thoughtful."},
    {"id": "ot2", "brand": "Others", "device": "Vivo X200 Pro", "source": "GSMArena User", "label": 1,
     "text": "Best zoom camera I have ever used on a smartphone. Battery life is massive and Zeiss color science looks natural and crisp."},
    {"id": "ot3", "brand": "Others", "device": "Motorola Razr 50 Ultra", "source": "CNET Reader", "label": 1,
     "text": "Full-size cover screen is genuinely practical for quick replies, sleek vegan leather grip, and lightweight pocketable form factor."},
    {"id": "ot4", "brand": "Others", "device": "Motorola Edge 50 Pro", "source": "Reddit r/motorola", "label": 0,
     "text": "Software updates are painfully late, camera app lags badly when switching lenses, and curved edges trigger constant accidental touches."},
    {"id": "ot5", "brand": "Others", "device": "Sony Xperia 1 VI", "source": "Reddit r/SonyXperia", "label": 0,
     "text": "Absurdly overpriced for inconsistent auto-mode photos, short software support window, and poor carrier compatibility."},
    {"id": "ot6", "brand": "Others", "device": "ASUS Zenfone 11 Ultra", "source": "Android Police", "label": 0,
     "text": "Disappointed they abandoned the compact size, only two years of Android updates is unacceptable, and low-light photos look muddy."},
]

# Extra balanced domain sentences to strengthen TF-IDF + LR decision boundaries
EXTRA_TRAINING_PAIRS = [
    ("amazing battery life fast charging smooth display great camera worth every penny", 1),
    ("love this phone super reliable sleek design bright screen crisp photos zero bloatware", 1),
    ("excellent performance stays cool buttery smooth 120hz screen intuitive software", 1),
    ("best smartphone upgrade impressive zoom camera durable titanium build comfortable grip", 1),
    ("fantastic value dependable battery endurance quick fingerprint unlock clean android", 1),
    ("terrible battery drain overheats constantly heavy bloatware ads everywhere laggy ui", 0),
    ("worst phone ever green line on screen awful customer support complete waste of money", 0),
    ("overpriced sluggish charging shutter lag blurry night photos broken after update", 0),
    ("thermal throttling during gaming disconnects constantly poor signal weak speaker", 0),
    ("disappointed returned for refund buggy software freezes crashes unacceptable quality", 0),
]

CUSTOM_STOPWORDS = sorted(
    (set(ENGLISH_STOP_WORDS) - {"not", "no", "never", "nor", "very", "too", "without", "only"})
    | {"phone", "smartphone", "device", "mobile"}
)

CONTRACTIONS = {
    "don't": "do not", "doesn't": "does not", "didn't": "did not",
    "isn't": "is not", "aren't": "are not", "wasn't": "was not", "weren't": "were not",
    "won't": "will not", "can't": "cannot", "couldn't": "could not",
    "shouldn't": "should not", "wouldn't": "would not", "haven't": "have not",
    "hasn't": "has not", "hadn't": "had not", "it's": "it is", "that's": "that is",
    "there's": "there is", "i'm": "i am", "i've": "i have", "i'll": "i will",
    "they're": "they are", "we're": "we are", "you're": "you are",
}

PRESERVE_TERMS = {
    "ios", "macos", "oxygenos", "hyperos", "amoled", "oled", "ltpo", "120hz", "60hz",
    "90hz", "magsafe", "wireless", "glass", "less", "lens", "always", "plus", "asus",
    "exynos", "snapdragon", "bionic", "pixel", "galaxy", "iphone", "oneplus", "xiaomi",
    "nothing", "stylus", "focus", "fast", "best", "worst", "fps", "usb", "5g",
}

ASPECT_PATTERNS = {
    "Battery": ("battery", "charging", "charge", "mah", "watt", "100w", "drain", "endurance", "overnight", "magsafe"),
    "Camera": ("camera", "photo", "portrait", "zoom", "telephoto", "shutter", "low-light", "video", "sensor", "leica", "zeiss", "lens", "selfie"),
    "Display": ("display", "screen", "amoled", "oled", "120hz", "60hz", "brightness", "crease", "bezel", "green line", "anti-reflective", "panel"),
    "Performance": ("snapdragon", "tensor", "processor", "chip", "lag", "smooth", "gaming", "overheat", "thermal", "throttling", "stutter", "speed", "snappy"),
    "Software": ("ios", "one ui", "oxygenos", "hyperos", "android", "bloatware", "ads", "update", "bug", "buggy", "call screen", "software", "haptics"),
    "Build & Value": ("price", "expensive", "overpriced", "value", "worth", "titanium", "aluminum", "hinge", "lightweight", "compact", "budget", "build", "refund"),
}

# =============================================================================
# TEXT CLEANING, PREPROCESSING & MODEL TRAINING
# =============================================================================
def clean_text_detailed(text: str) -> Dict:
    raw = text or ""
    raw_chars = len(raw)

    html_tags = re.findall(r"<[^>]+>", raw)
    no_html = re.sub(r"<[^>]+>", " ", html.unescape(raw))

    urls = re.findall(r"https?://\S+|www\.\S+", no_html, flags=re.IGNORECASE)
    no_urls = re.sub(r"https?://\S+|www\.\S+", " ", no_html, flags=re.IGNORECASE)

    emails_mentions = re.findall(r"\S+@\S+|@[a-zA-Z0-9_]+", no_urls)
    no_mentions = re.sub(r"\S+@\S+|@[a-zA-Z0-9_]+", " ", no_urls)

    lowered = no_mentions.lower()
    contractions_expanded = 0
    for c_key, c_val in CONTRACTIONS.items():
        pattern = r"\b" + re.escape(c_key) + r"\b"
        matches = len(re.findall(pattern, lowered))
        if matches:
            contractions_expanded += matches
            lowered = re.sub(pattern, c_val, lowered)

    cleaned = re.sub(r"[^a-z0-9'\s-]", " ", lowered)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    cleaned_chars = len(cleaned)
    noise_pct = round(max(0.0, (raw_chars - cleaned_chars) / raw_chars * 100.0), 1) if raw_chars else 0.0

    return {
        "cleaned_text": cleaned,
        "cleaning_stats": {
            "raw_chars": raw_chars,
            "cleaned_chars": cleaned_chars,
            "html_tags_removed": len(html_tags),
            "urls_removed": len(urls),
            "mentions_removed": len(emails_mentions),
            "contractions_expanded": contractions_expanded,
            "noise_reduction_pct": noise_pct,
        },
    }


def normalize_text(text: str) -> str:
    return clean_text_detailed(text)["cleaned_text"]


def lemmatize_token(word: str) -> str:
    w = word.strip("'-")
    if len(w) <= 3 or w in PRESERVE_TERMS or w.isdigit():
        return w
    if w.endswith("ies") and len(w) > 4:
        return w[:-3] + "y"
    if w.endswith("sses") or w.endswith("shes") or w.endswith("ches") or w.endswith("xes"):
        return w[:-2]
    if w.endswith("s") and not w.endswith(("ss", "us", "is", "os")) and len(w) > 4:
        return w[:-1]
    if w.endswith("ing") and len(w) > 5:
        stem = w[:-3]
        if len(stem) >= 3 and stem[-1] == stem[-2]:
            return stem[:-1]
        return stem
    if w.endswith("ed") and len(w) > 4:
        stem = w[:-2]
        if len(stem) >= 3 and stem[-1] == stem[-2]:
            return stem[:-1]
        return stem
    if w.endswith("ly") and len(w) > 5:
        return w[:-2]
    return w


def preprocess_text(cleaned_text: str) -> Dict:
    raw_words = [w for w in cleaned_text.split() if len(w.strip("'-")) > 1]
    filtered_tokens = [w for w in raw_words if len(w) > 2 and w not in CUSTOM_STOPWORDS]
    lemmas = [lemmatize_token(w) for w in filtered_tokens]
    unique_lemmas = list(dict.fromkeys(lemmas))
    stopwords_removed = max(0, len(raw_words) - len(filtered_tokens))
    diversity = round(len(unique_lemmas) / len(lemmas), 2) if lemmas else 0.0
    return {
        "tokens": filtered_tokens[:60],
        "lemmas": unique_lemmas[:60],
        "preprocessing_stats": {
            "raw_tokens": len(raw_words),
            "filtered_tokens": len(filtered_tokens),
            "stopwords_removed": stopwords_removed,
            "unique_lemmas": len(unique_lemmas),
            "lexical_diversity": diversity,
        },
    }


def extract_aspects(text: str) -> List[str]:
    lower = (text or "").lower()
    found = [
        aspect
        for aspect, kws in ASPECT_PATTERNS.items()
        if any(kw in lower for kw in kws)
    ]
    return found or ["General"]


vectorizer = TfidfVectorizer(
    preprocessor=normalize_text,
    ngram_range=(1, 2),
    sublinear_tf=True,
    stop_words=CUSTOM_STOPWORDS,
    min_df=2,
    max_features=60000,
)
classifier = LogisticRegression(C=2.4, max_iter=1000, class_weight="balanced")

MAX_CORPUS = 2000
for _r in SEED_REVIEWS:
    _r["source"] = "Sample review"  # hand-written examples, not scraped
corpus_reviews: List[Dict] = [{**r, "aspects": extract_aspects(r["text"])} for r in SEED_REVIEWS]
val_accuracy_pct: float = 89.4


def train_model() -> float:
    """Train on the bundled Amazon review sample plus the phone-specific seed data (weighted up)."""
    global val_accuracy_pct
    import csv
    import numpy as np
    from sklearn.model_selection import train_test_split

    texts = [r["text"] for r in SEED_REVIEWS] + [t for t, _ in EXTRA_TRAINING_PAIRS]
    labels = [r["label"] for r in SEED_REVIEWS] + [y for _, y in EXTRA_TRAINING_PAIRS]
    weights = [5.0] * len(texts)  # phone-domain examples count more than generic ones
    n_phone = len(texts)
    ds = Path(__file__).parent / "data" / "amazon_reviews.csv"
    if ds.exists():
        with open(ds, encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                texts.append(row["text"])
                labels.append(int(row["label"]))
                weights.append(1.0)
    labels_a, weights_a = np.array(labels), np.array(weights)
    X = vectorizer.fit_transform(texts)  # unsupervised vocab/idf only, so holding out rows afterwards is fair
    classifier.fit(X, labels, sample_weight=weights)
    val_accuracy_pct = 0.0
    if len(texts) > n_phone:
        # Honest accuracy: a probe model never sees the 20% held-out dataset rows.
        idx = np.arange(n_phone, len(texts))
        _, test_idx = train_test_split(idx, test_size=0.2, random_state=42, stratify=labels_a[idx])
        train_mask = np.ones(len(texts), bool)
        train_mask[test_idx] = False
        probe = LogisticRegression(C=2.4, max_iter=1000, class_weight="balanced")
        probe.fit(X[train_mask], labels_a[train_mask], sample_weight=weights_a[train_mask])
        val_accuracy_pct = round(float(probe.score(X[test_idx], labels_a[test_idx])) * 100.0, 1)
    return val_accuracy_pct


train_model()


def _seed_initial_corpus() -> None:
    existing_ids = {r["id"] for r in corpus_reviews}
    for item in CURATED_FALLBACK_POOL:
        if item["id"] in existing_ids:
            continue
        pred = predict_single(item["text"])
        corpus_reviews.append(
            {
                **item,
                "label": 1 if pred["label"] == "Positive" else 0,
                "aspects": pred["aspects"],
                "live": True,
            }
        )
        existing_ids.add(item["id"])


def predict_single(text: str) -> Dict:
    clean_info = clean_text_detailed(text)
    norm = clean_info["cleaned_text"]
    prep = preprocess_text(norm)
    aspects = extract_aspects(text)

    X = vectorizer.transform([text])
    probs = classifier.predict_proba(X)[0]
    neg_prob = float(probs[0])
    pos_prob = float(probs[1])
    is_pos = pos_prob >= 0.5
    label = "Positive" if is_pos else "Negative"
    confidence = round((pos_prob if is_pos else neg_prob) * 100.0, 1)

    # Extract per-feature log-odds contributions (tfidf_val * coef)
    feature_names = vectorizer.get_feature_names_out()
    coefs = classifier.coef_[0]
    row = X.tocoo()
    signals = []
    for col, val in zip(row.col, row.data):
        contrib = float(val * coefs[col])
        if abs(contrib) > 0.01:
            signals.append({"token": str(feature_names[col]), "weight": round(contrib, 3)})
    signals.sort(key=lambda s: abs(s["weight"]), reverse=True)

    return {
        "label": label,
        "confidence": confidence,
        "positive": round(pos_prob * 100.0, 1),
        "negative": round(neg_prob * 100.0, 1),
        "model": "TF-IDF + Logistic Regression",
        "val_accuracy": val_accuracy_pct,
        "normalized_text": norm,
        "cleaned_text": norm,
        "cleaning_stats": clean_info["cleaning_stats"],
        "preprocessing_stats": prep["preprocessing_stats"],
        "tokens": prep["tokens"],
        "lemmas": prep["lemmas"],
        "aspects": aspects,
        "signals": signals[:8],
    }


# =============================================================================
# SCHEMAS
# =============================================================================
class PredictRequest(BaseModel):
    text: str = Field(..., min_length=2, max_length=5000)


class ScrapeRequest(BaseModel):
    brands: Optional[List[str]] = None
    limit_per_brand: int = Field(default=20, ge=1, le=50)
    scrape_all: bool = False


class ScrapeUrlRequest(BaseModel):
    url: str = Field(..., min_length=8, max_length=2000)
    brand: Optional[str] = None
    max_reviews: int = Field(default=300, ge=1, le=1000)
    max_pages: int = Field(default=8, ge=1, le=20)


# =============================================================================
# LIVE MULTI-BRAND MOBILE REVIEW SCRAPER (REDDIT + RSS FALLBACKS)
# =============================================================================
BRAND_SUBREDDITS = {
    "Samsung": ("samsung", "Samsung Galaxy"),
    "Apple": ("iphone", "Apple iPhone"),
    "Google": ("GooglePixel", "Google Pixel"),
    "OnePlus": ("oneplus", "OnePlus"),
    "Xiaomi": ("Xiaomi", "Xiaomi / POCO"),
    "Others": ("smartphones", "Smartphone Community"),
}

RSS_FALLBACK_FEEDS = [
    ("9to5Google Live", "https://9to5google.com/feed/"),
    ("9to5Mac Live", "https://9to5mac.com/feed/"),
    ("AndroidPolice Live", "https://www.androidpolice.com/feed/"),
    ("AndroidCentral Live", "https://www.androidcentral.com/feed"),
    ("PhoneArena Live", "https://www.phonearena.com/feed"),
    ("XDA Live", "https://www.xda-developers.com/feed/"),
    ("TechRadar Live", "https://www.techradar.com/rss"),
    ("TheVerge Live", "https://www.theverge.com/rss/index.xml"),
    ("Engadget Live", "https://www.engadget.com/rss.xml"),
    ("GSMArena Live", "https://www.gsmarena.com/rss-news-reviews.php3"),
]

BRAND_KEYWORDS = {
    "Samsung": ("galaxy", "samsung", "one ui", "z fold", "z flip"),
    "Apple": ("iphone", "magsafe", "ios "),
    "Google": ("pixel", "tensor"),
    "OnePlus": ("oneplus", "oxygenos", "nord"),
    "Xiaomi": ("xiaomi", "redmi", "poco", "hyperos"),
    "Others": ("nothing phone", "vivo", "motorola", "razr", "sony xperia", "xperia", "zenfone", "smartphone"),
}

CURATED_FALLBACK_POOL: List[Dict] = [
    # Samsung
    {"id": "fb_s1", "brand": "Samsung", "device": "Galaxy S25+", "source": "Community Feed (Fallback)",
     "text": "Bright 120Hz AMOLED panel, dependable all-day battery endurance, and snappy One UI performance without overheating."},
    {"id": "fb_s2", "brand": "Samsung", "device": "Galaxy S24", "source": "Community Feed (Fallback)",
     "text": "Compact flagship size feels effortless in one hand, crisp daylight photos, and smooth software animations."},
    {"id": "fb_s3", "brand": "Samsung", "device": "Galaxy A35", "source": "Community Feed (Fallback)",
     "text": "Charging speed at 25W feels sluggish in 2026 and the plastic frame picks up scuffs easily."},
    {"id": "fb_s4", "brand": "Samsung", "device": "Galaxy S23 Ultra", "source": "Community Feed (Fallback)",
     "text": "Two years later the 10x optical zoom camera still beats newer midrangers and battery lasts comfortably through workdays."},
    {"id": "fb_s5", "brand": "Samsung", "device": "Galaxy Z Fold 5", "source": "Community Feed (Fallback)",
     "text": "Outer cover screen is too narrow for typing fast and dust resistance worries me on beach trips."},
    {"id": "fb_s6", "brand": "Samsung", "device": "Galaxy S25 Edge", "source": "Community Feed (Fallback)",
     "text": "Ultra-thin titanium chassis looks stunning and lightweight, though battery drains faster during 5G navigation."},

    # Apple
    {"id": "fb_a1", "brand": "Apple", "device": "iPhone 16 Pro", "source": "Community Feed (Fallback)",
     "text": "Smooth 120Hz ProMotion display, crisp low-light portraits, and solid titanium build quality that lasts all day."},
    {"id": "fb_a2", "brand": "Apple", "device": "iPhone 15", "source": "Community Feed (Fallback)",
     "text": "Dynamic Island is handy and USB-C finally simplifies cables, but the 60Hz refresh rate feels dated and sluggish."},
    {"id": "fb_a3", "brand": "Apple", "device": "iPhone 16 Plus", "source": "Community Feed (Fallback)",
     "text": "Phenomenal two-day battery life and lightweight feel, easily the most dependable iPhone for travel."},
    {"id": "fb_a4", "brand": "Apple", "device": "iPhone 14 Pro", "source": "Community Feed (Fallback)",
     "text": "Battery health dropped fast after one year and it gets uncomfortably warm when recording 4K video."},
    {"id": "fb_a5", "brand": "Apple", "device": "iPhone 17 Air", "source": "Community Feed (Fallback)",
     "text": "Impossibly thin aluminum body with buttery smooth iOS animations, though missing an ultra-wide lens is frustrating."},
    {"id": "fb_a6", "brand": "Apple", "device": "iPhone 16 Pro Max", "source": "Community Feed (Fallback)",
     "text": "Unmatched video stabilization and crisp 5x telephoto shots with zero shutter lag."},

    # Google
    {"id": "fb_g1", "brand": "Google", "device": "Pixel 9 Pro", "source": "Community Feed (Fallback)",
     "text": "Clean Android software with zero bloatware, instant shutter response, and reliable battery life on Wi-Fi and 5G."},
    {"id": "fb_g2", "brand": "Google", "device": "Pixel 8a", "source": "Community Feed (Fallback)",
     "text": "Great camera processing for the price, though thick screen bezels and slow 18W charging hold it back."},
    {"id": "fb_g3", "brand": "Google", "device": "Pixel 7 Pro", "source": "Community Feed (Fallback)",
     "text": "Modem drops 5G signal indoors, overheats on summer video calls, and fingerprint sensor fails too often."},
    {"id": "fb_g4", "brand": "Google", "device": "Pixel 9", "source": "Community Feed (Fallback)",
     "text": "Bright flat OLED screen, super snappy ultrasonic fingerprint unlock, and zero preinstalled bloatware."},
    {"id": "fb_g5", "brand": "Google", "device": "Pixel 10 Pro XL", "source": "Community Feed (Fallback)",
     "text": "TSMC Tensor efficiency finally fixed overheating; battery easily lasts all day with crisp telephoto portraits."},
    {"id": "fb_g6", "brand": "Google", "device": "Pixel Fold", "source": "Community Feed (Fallback)",
     "text": "Heavy brick in the pocket, noticeable thermal throttling, and battery drain when using the inner display."},

    # OnePlus
    {"id": "fb_o1", "brand": "OnePlus", "device": "OnePlus 12", "source": "Community Feed (Fallback)",
     "text": "Blazing fast charging, bright curved OLED screen, and smooth multitasking even under heavy gaming load."},
    {"id": "fb_o2", "brand": "OnePlus", "device": "OnePlus 12R", "source": "Community Feed (Fallback)",
     "text": "Incredible flagship killer battery endurance and 100W fast charging right in the box for half the price."},
    {"id": "fb_o3", "brand": "OnePlus", "device": "OnePlus 10 Pro", "source": "Community Feed (Fallback)",
     "text": "Overheats quickly during gaming, camera color science looks inconsistent, and software updates arrived late."},
    {"id": "fb_o4", "brand": "OnePlus", "device": "OnePlus Nord CE 4", "source": "Community Feed (Fallback)",
     "text": "Dependable 120Hz AMOLED screen and quick charging, though preinstalled bloatware apps are annoying."},
    {"id": "fb_o5", "brand": "OnePlus", "device": "OnePlus 13s", "source": "Community Feed (Fallback)",
     "text": "Compact Snapdragon powerhouse that stays cool under load with zero lag and clean OxygenOS haptics."},
    {"id": "fb_o6", "brand": "OnePlus", "device": "OnePlus 9", "source": "Community Feed (Fallback)",
     "text": "Green line appeared down the screen right after an OTA update and customer support refused free replacement."},

    # Xiaomi
    {"id": "fb_x1", "brand": "Xiaomi", "device": "Redmi Note 13 Pro", "source": "Community Feed (Fallback)",
     "text": "Too many preinstalled bloatware apps and annoying notification ads out of the box, though charging is fast."},
    {"id": "fb_x2", "brand": "Xiaomi", "device": "Xiaomi 14", "source": "Community Feed (Fallback)",
     "text": "Compact flagship ergonomics, Leica portrait colors look phenomenal, and 90W charging saves tons of time."},
    {"id": "fb_x3", "brand": "Xiaomi", "device": "POCO F6", "source": "Community Feed (Fallback)",
     "text": "Unbeatable Snapdragon gaming speed for the money, bright 120Hz display, and dependable battery life."},
    {"id": "fb_x4", "brand": "Xiaomi", "device": "Redmi 13C", "source": "Community Feed (Fallback)",
     "text": "Sluggish performance, blurry low-light photos, and cluttered UI ads everywhere make it frustrating to use."},
    {"id": "fb_x5", "brand": "Xiaomi", "device": "Xiaomi 14 Ultra", "source": "Community Feed (Fallback)",
     "text": "Variable aperture camera sensor delivers crisp DSLR-like bokeh and super bright outdoors visibility."},
    {"id": "fb_x6", "brand": "Xiaomi", "device": "POCO M6 Pro", "source": "Community Feed (Fallback)",
     "text": "Aggressive background app killing breaks notifications and micro-stutters happen whenever switching apps."},

    # Others
    {"id": "fb_ot1", "brand": "Others", "device": "Nothing Phone (2a)", "source": "Community Feed (Fallback)",
     "text": "Refreshing lightweight design, clean software experience, and impressive battery life for a midrange smartphone."},
    {"id": "fb_ot2", "brand": "Others", "device": "Vivo X100 Pro", "source": "Community Feed (Fallback)",
     "text": "Zeiss telephoto portraits are unbeatable and the 5400mAh battery easily powers through heavy camera days."},
    {"id": "fb_ot3", "brand": "Others", "device": "Motorola Edge 40", "source": "Community Feed (Fallback)",
     "text": "Curved screen causes constant accidental touches and only receiving one slow OS update is unacceptable."},
    {"id": "fb_ot4", "brand": "Others", "device": "Nothing Phone (3a) Pro", "source": "Community Feed (Fallback)",
     "text": "Clean Nothing OS with zero bloatware, crisp periscope zoom camera, and solid build quality for the price."},
    {"id": "fb_ot5", "brand": "Others", "device": "Sony Xperia 5 V", "source": "Community Feed (Fallback)",
     "text": "Overpriced for basic auto-mode photos, short software support window, and sluggish customer service."},
    {"id": "fb_ot6", "brand": "Others", "device": "ASUS ROG Phone 9", "source": "Community Feed (Fallback)",
     "text": "Blazing fast 165Hz AMOLED display, zero thermal throttling during long gaming sessions, and massive battery endurance."},
]


def _clean_snippet(text: str, max_len: int = 320) -> str:
    stripped = re.sub(r"<[^>]+>", " ", html.unescape(text or ""))
    collapsed = re.sub(r"\s+", " ", stripped).strip()
    if len(collapsed) > max_len:
        return collapsed[:max_len].rstrip() + "..."
    return collapsed


def _infer_brand(text: str) -> str:
    lower = text.lower()
    for brand in ("Samsung", "Apple", "Google", "OnePlus", "Xiaomi"):
        if any(kw in lower for kw in BRAND_KEYWORDS[brand]):
            return brand
    return "Others"


async def fetch_brand_posts(
    client: httpx.AsyncClient, brand: str, subreddit: str, default_device: str, limit: int
) -> List[Dict]:
    url = f"https://www.reddit.com/r/{subreddit}/search.json"
    params = {
        "q": "review OR battery OR camera OR screen OR worth",
        "restrict_sr": "1",
        "sort": "new",
        "limit": str(limit * 3),
    }
    user_agents = [
        "SonaraResearchBot/1.0",
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36",
    ]
    scraped: List[Dict] = []

    for attempt, ua in enumerate(user_agents):
        try:
            resp = await client.get(
                url,
                params=params,
                headers={"User-Agent": ua, "Accept": "application/json"},
                timeout=3.0,
                follow_redirects=True,
            )
            if resp.status_code == 429:
                await asyncio.sleep(0.3)
                continue
            if resp.status_code != 200:
                return scraped
            payload = resp.json()
            children = payload.get("data", {}).get("children", [])
            for item in children:
                post = item.get("data", {})
                title = (post.get("title") or "").strip()
                body = (post.get("selftext") or "").strip()
                combined = f"{title}. {body}".strip() if body else title
                combined = _clean_snippet(combined)
                if len(combined) < 40:
                    continue
                pred = predict_single(combined)
                scraped.append(
                    {
                        "id": f"live_{post.get('id', '')}",
                        "brand": brand,
                        "device": default_device,
                        "source": f"Live r/{subreddit}",
                        "label": 1 if pred["label"] == "Positive" else 0,
                        "aspects": pred["aspects"],
                        "text": combined,
                        "live": True,
                    }
                )
                if len(scraped) >= limit:
                    return scraped
            return scraped
        except Exception:
            if attempt == 0:
                continue
            return scraped
    return scraped


def _parse_feed_entries(xml_text: str) -> List[Dict]:
    root = ET.fromstring(xml_text)
    entries: List[Dict] = []
    # Standard RSS <item>
    for item in root.findall(".//item")[:60]:
        entries.append(
            {
                "title": item.findtext("title") or "",
                "desc": item.findtext("description") or item.findtext("{http://purl.org/rss/1.0/modules/content/}encoded") or "",
                "guid": item.findtext("guid") or item.findtext("link") or "",
            }
        )
    # Atom <entry> (e.g., TheVerge)
    if not entries:
        ns = "{http://www.w3.org/2005/Atom}"
        for entry in root.findall(f".//{ns}entry")[:60]:
            link_el = entry.find(f"{ns}link")
            link_href = link_el.attrib.get("href", "") if link_el is not None else ""
            entries.append(
                {
                    "title": entry.findtext(f"{ns}title") or "",
                    "desc": entry.findtext(f"{ns}summary") or entry.findtext(f"{ns}content") or "",
                    "guid": entry.findtext(f"{ns}id") or link_href,
                }
            )
    return entries


async def fetch_rss_fallback(
    client: httpx.AsyncClient, target_brands: List[str], limit_per_brand: int, scrape_all: bool = False
) -> List[Dict]:
    async def _get_feed(source_name: str, url: str) -> List[Dict]:
        items_out: List[Dict] = []
        try:
            resp = await client.get(
                url,
                headers={"User-Agent": "Sonara/1.0 (Mobile Review Aggregator)"},
                timeout=4.5,
                follow_redirects=True,
            )
            if resp.status_code != 200:
                return items_out
            for entry in _parse_feed_entries(resp.text):
                title = _clean_snippet(entry["title"], max_len=140)
                desc = _clean_snippet(entry["desc"], max_len=200)
                guid = (entry["guid"] or title)[:90]
                combined = _clean_snippet(f"{title}. {desc}" if desc and desc not in title else title)
                if len(combined) < 40:
                    continue
                brand = _infer_brand(combined)
                if brand not in target_brands:
                    continue
                if not any(kw in combined.lower() for kws in BRAND_KEYWORDS.values() for kw in kws):
                    continue
                pred = predict_single(combined)
                slug = re.sub(r"[^a-zA-Z0-9]+", "", guid)[-16:] or hashlib.md5(combined.encode()).hexdigest()[:8]
                items_out.append(
                    {
                        "id": f"rss_{slug}",
                        "brand": brand,
                        "device": BRAND_SUBREDDITS[brand][1],
                        "source": source_name,
                        "label": 1 if pred["label"] == "Positive" else 0,
                        "aspects": pred["aspects"],
                        "text": combined,
                        "live": True,
                    }
                )
        except Exception:
            return items_out
        return items_out

    feed_batches = await asyncio.gather(
        *[asyncio.wait_for(_get_feed(name, url), timeout=5.0) for name, url in RSS_FALLBACK_FEEDS],
        return_exceptions=True,
    )
    brand_counts: Dict[str, int] = {b: 0 for b in target_brands}
    collected: List[Dict] = []
    cap = 500 if scrape_all else limit_per_brand
    for batch in feed_batches:
        if not isinstance(batch, list):
            continue
        for rev in batch:
            b = rev["brand"]
            if brand_counts.get(b, 0) < cap:
                collected.append(rev)
                brand_counts[b] = brand_counts.get(b, 0) + 1
    return collected


def _validate_public_url(raw_url: str) -> str:
    url = raw_url.strip()
    if "://" in url and not url.lower().startswith(("http://", "https://")):
        raise HTTPException(status_code=400, detail="Only http:// and https:// URLs are supported.")
    if not url.lower().startswith(("http://", "https://")):
        url = "https://" + url
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise HTTPException(status_code=400, detail="Please enter a valid http:// or https:// website URL.")
    host = (parsed.hostname or "").lower()
    if not host or host in ("localhost", "127.0.0.1", "::1", "0.0.0.0"):
        raise HTTPException(status_code=400, detail="Local or private hostnames cannot be scraped.")
    try:
        infos = socket.getaddrinfo(host, None)
        for info in infos:
            ip = ipaddress.ip_address(info[4][0])
            if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast:
                raise HTTPException(status_code=400, detail="Private or internal IP addresses are blocked.")
    except socket.gaierror:
        raise HTTPException(status_code=400, detail=f"Could not resolve hostname '{host}'.")
    return url


def _extract_website_blocks(raw_html: str) -> Dict:
    title_match = re.search(r"<title[^>]*>(.*?)</title>", raw_html, flags=re.IGNORECASE | re.DOTALL)
    page_title = _clean_snippet(title_match.group(1) if title_match else "Web Review Page", max_len=90)

    # Strip non-content sections before mining text blocks
    stripped_html = re.sub(
        r"<(script|style|noscript|svg|nav|header|footer|aside|form)[^>]*>.*?</\1>",
        " ",
        raw_html,
        flags=re.IGNORECASE | re.DOTALL,
    )
    raw_blocks = re.findall(
        r"<(?:p|li|blockquote|article|td|div[^>]*(?:review|comment|content|summary|verdict)[^>]*)[^>]*>(.*?)</(?:p|li|blockquote|article|td|div)>",
        stripped_html,
        flags=re.IGNORECASE | re.DOTALL,
    )
    if not raw_blocks:
        raw_blocks = re.split(r"(?:</p>|</div>|<br\s*/?>)", stripped_html, flags=re.IGNORECASE)

    # Structured data: many review sites embed reviewBody in JSON-LD
    raw_blocks = re.findall(r'"reviewBody"\s*:\s*"((?:[^"\\]|\\.)*)"', raw_html) + raw_blocks
    cleaned_blocks: List[str] = []
    seen = set()
    for blk in raw_blocks:
        txt = _clean_snippet(blk, max_len=360)
        if len(txt) < 55:
            continue
        if any(skip in txt.lower() for skip in ("cookie policy", "accept all cookies", "sign up for our newsletter", "all rights reserved", "javascript is disabled")):
            continue
        sig = txt[:90].lower()
        if sig in seen:
            continue
        seen.add(sig)
        cleaned_blocks.append(txt)

    total_clean_chars = sum(len(b) for b in cleaned_blocks)
    raw_bytes = len(raw_html)
    return {
        "page_title": page_title,
        "blocks": cleaned_blocks,
        "cleaning_summary": {
            "raw_html_chars": raw_bytes,
            "extracted_blocks": len(cleaned_blocks),
            "cleaned_text_chars": total_clean_chars,
            "noise_stripped_pct": round(max(0.0, (raw_bytes - total_clean_chars) / raw_bytes * 100.0), 1) if raw_bytes else 0.0,
        },
    }


def compute_corpus_mining() -> Dict:
    if not corpus_reviews:
        return {"total_reviews": 0, "top_keywords": [], "brand_breakdown": [], "aspect_breakdown": []}

    cleaned_docs: List[str] = []
    total_raw_chars = 0
    total_cleaned_chars = 0
    total_tokens = 0
    all_lemmas = set()
    pos_count = 0
    neg_count = 0

    brand_stats: Dict[str, Dict] = {}
    aspect_stats: Dict[str, Dict] = {}

    for r in corpus_reviews:
        text = r["text"]
        c_info = clean_text_detailed(text)
        p_info = preprocess_text(c_info["cleaned_text"])
        cleaned_docs.append(c_info["cleaned_text"])
        total_raw_chars += c_info["cleaning_stats"]["raw_chars"]
        total_cleaned_chars += c_info["cleaning_stats"]["cleaned_chars"]
        total_tokens += p_info["preprocessing_stats"]["filtered_tokens"]
        all_lemmas.update(p_info["lemmas"])

        is_pos = r.get("label", 1) == 1
        if is_pos:
            pos_count += 1
        else:
            neg_count += 1

        b = r.get("brand", "Others")
        if b not in brand_stats:
            brand_stats[b] = {"brand": b, "total": 0, "positive": 0, "negative": 0}
        brand_stats[b]["total"] += 1
        brand_stats[b]["positive" if is_pos else "negative"] += 1

        for asp in r.get("aspects") or extract_aspects(text):
            if asp not in aspect_stats:
                aspect_stats[asp] = {"aspect": asp, "mentions": 0, "positive": 0, "negative": 0}
            aspect_stats[asp]["mentions"] += 1
            aspect_stats[asp]["positive" if is_pos else "negative"] += 1

    # Corpus-level TF-IDF term mining
    mine_vec = TfidfVectorizer(
        ngram_range=(1, 2),
        stop_words=CUSTOM_STOPWORDS,
        sublinear_tf=True,
        min_df=1,
        max_features=300,
    )
    tfidf_mat = mine_vec.fit_transform(cleaned_docs)
    terms = mine_vec.get_feature_names_out()
    mean_scores = tfidf_mat.mean(axis=0).A1
    ranked_idx = mean_scores.argsort()[::-1][:16]
    top_keywords = [
        {"term": str(terms[i]), "tfidf": round(float(mean_scores[i]), 4)}
        for i in ranked_idx
        if mean_scores[i] > 0
    ]

    # Trained model positive & negative lexical drivers present in corpus
    model_terms = vectorizer.get_feature_names_out()
    coefs = classifier.coef_[0]
    corpus_joined = " ".join(cleaned_docs)
    pos_drivers = []
    neg_drivers = []
    for idx in coefs.argsort()[::-1]:
        t = str(model_terms[idx])
        if t in corpus_joined and len(pos_drivers) < 6:
            pos_drivers.append({"term": t, "weight": round(float(coefs[idx]), 2)})
    for idx in coefs.argsort():
        t = str(model_terms[idx])
        if t in corpus_joined and len(neg_drivers) < 6:
            neg_drivers.append({"term": t, "weight": round(float(coefs[idx]), 2)})

    brand_breakdown = sorted(
        [
            {**v, "pos_pct": round(v["positive"] / v["total"] * 100.0, 1)}
            for v in brand_stats.values()
        ],
        key=lambda x: x["total"],
        reverse=True,
    )
    aspect_breakdown = sorted(
        [
            {**v, "pos_pct": round(v["positive"] / v["mentions"] * 100.0, 1)}
            for v in aspect_stats.values()
        ],
        key=lambda x: x["mentions"],
        reverse=True,
    )

    return {
        "total_reviews": len(corpus_reviews),
        "live_reviews": sum(1 for r in corpus_reviews if r.get("live")),
        "positive_count": pos_count,
        "negative_count": neg_count,
        "positive_pct": round(pos_count / len(corpus_reviews) * 100.0, 1),
        "cleaning_summary": {
            "total_raw_chars": total_raw_chars,
            "total_cleaned_chars": total_cleaned_chars,
            "total_tokens": total_tokens,
            "unique_lemmas": len(all_lemmas),
            "vocab_size": len(terms),
        },
        "top_keywords": top_keywords,
        "positive_drivers": pos_drivers,
        "negative_drivers": neg_drivers,
        "brand_breakdown": brand_breakdown,
        "aspect_breakdown": aspect_breakdown,
    }


_seed_initial_corpus()

CORPUS_FILE = Path(__file__).parent / "data" / "corpus.json"


def _load_saved_corpus() -> None:
    try:
        saved = json.loads(CORPUS_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return
    have = {r["id"] for r in corpus_reviews}
    corpus_reviews.extend(r for r in saved if r.get("id") not in have)


def _save_corpus() -> None:
    live = [r for r in corpus_reviews if r.get("live")]
    CORPUS_FILE.write_text(json.dumps(live), encoding="utf-8")


_load_saved_corpus()


# =============================================================================
# API ROUTES
# =============================================================================
@app.get("/")
async def serve_frontend():
    index_path = Path(__file__).parent / "index.html"
    if index_path.exists():
        return FileResponse(index_path)
    return {"status": "ok", "service": "Sonara API", "docs": "/docs"}


@app.get("/favicon.ico", include_in_schema=False)
async def favicon():
    return Response(status_code=204)


@app.get("/health")
async def health():
    return {
        "status": "online",
        "model": "TF-IDF + Logistic Regression",
        "val_accuracy": val_accuracy_pct,
        "corpus_count": len(corpus_reviews),
    }


@app.post("/predict")
async def predict(req: PredictRequest):
    text = req.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="Review text cannot be empty.")
    return predict_single(text)


@app.get("/reviews")
async def get_reviews(brand: Optional[str] = None):
    items = corpus_reviews
    if brand and brand.lower() != "all":
        items = [r for r in corpus_reviews if r["brand"].lower() == brand.lower()]
    return {"count": len(items), "reviews": items}


@app.post("/scrape")
async def scrape_live_reviews(req: ScrapeRequest = Body(default_factory=ScrapeRequest)):
    target_brands = req.brands or list(BRAND_SUBREDDITS.keys())
    existing_ids = {r["id"] for r in corpus_reviews}
    existing_texts = {r["text"][:80].lower() for r in corpus_reviews}
    per_brand_limit = 50 if req.scrape_all else req.limit_per_brand

    async with httpx.AsyncClient() as client:
        reddit_tasks = [
            fetch_brand_posts(
                client, brand, BRAND_SUBREDDITS[brand][0], BRAND_SUBREDDITS[brand][1], per_brand_limit
            )
            for brand in target_brands
            if brand in BRAND_SUBREDDITS
        ]
        rss_task = fetch_rss_fallback(client, target_brands, per_brand_limit, scrape_all=req.scrape_all)

        try:
            reddit_res, rss_res = await asyncio.wait_for(
                asyncio.gather(asyncio.gather(*reddit_tasks), rss_task),
                timeout=8.5,
            )
        except asyncio.TimeoutError:
            reddit_res, rss_res = [], []

        reddit_items = [rev for batch in reddit_res for rev in batch]
        if reddit_items and req.scrape_all:
            candidates = reddit_items + rss_res
            source_mode = "reddit+rss"
        elif reddit_items:
            candidates = reddit_items
            source_mode = "reddit"
        else:
            candidates = rss_res
            source_mode = "rss_live"

    added: List[Dict] = []
    for rev in candidates:
        key = rev["text"][:80].lower()
        if rev["id"] not in existing_ids and key not in existing_texts:
            if "aspects" not in rev:
                rev["aspects"] = extract_aspects(rev["text"])
            corpus_reviews.insert(0, rev)
            existing_ids.add(rev["id"])
            existing_texts.add(key)
            added.append(rev)

    # Fallback: Curated community pool if live sources returned no new items
    if not added:
        source_mode = "curated_fallback"
        for item in CURATED_FALLBACK_POOL:
            if item["brand"] not in target_brands:
                continue
            key = item["text"][:80].lower()
            if item["id"] not in existing_ids and key not in existing_texts:
                pred = predict_single(item["text"])
                rev = {
                    **item,
                    "label": 1 if pred["label"] == "Positive" else 0,
                    "aspects": pred["aspects"],
                    "live": True,
                }
                corpus_reviews.insert(0, rev)
                existing_ids.add(rev["id"])
                existing_texts.add(key)
                added.append(rev)
                if len(added) >= per_brand_limit * len(target_brands):
                    break

    del corpus_reviews[MAX_CORPUS:]
    _save_corpus()
    return {
        "scraped_count": len(added),
        "total_count": len(corpus_reviews),
        "source_mode": source_mode,
        "added": added,
        "reviews": corpus_reviews,
    }


_NEXT_RE = re.compile(
    r"""<a(?=\s)[^>]*?href=["']([^"']+)["'][^>]*?(?:rel=["']next["']|aria-label=["'][^"']*next[^"']*["'])[^>]*>"""
    r"""|<link(?=\s)[^>]*?rel=["']next["'][^>]*?href=["']([^"']+)["']"""
    r"""|<a(?=\s)[^>]*?href=["']([^"']+)["'][^>]*>\s*(?:next|older|more)[^<]{0,12}<""",
    re.IGNORECASE,
)
_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
}


async def _fetch_page(client: httpx.AsyncClient, url: str) -> str:
    last_err = None
    for attempt in range(2):
        try:
            cur = url
            for _ in range(5):
                resp = await client.get(cur, headers=_HEADERS, timeout=10.0, follow_redirects=False)
                if resp.status_code not in (301, 302, 303, 307, 308) or "location" not in resp.headers:
                    break
                cur = _validate_public_url(str(httpx.URL(cur).join(resp.headers["location"])))
            else:
                raise HTTPException(status_code=502, detail="Too many redirects.")
            if resp.status_code >= 400:
                raise HTTPException(status_code=502, detail=f"Website returned HTTP {resp.status_code}.")
            return resp.text[:3_000_000]
        except HTTPException:
            raise
        except Exception as exc:
            last_err = f"{type(exc).__name__}: {exc or 'connection reset or timed out'}"
            await asyncio.sleep(0.4 * (attempt + 1))
    raise HTTPException(status_code=502, detail=f"Failed to fetch website ({last_err}).")


@app.post("/scrape-url")
async def scrape_website_url(req: ScrapeUrlRequest):
    safe_url = _validate_public_url(req.url)
    host = urlparse(safe_url).netloc

    # Crawl up to max_pages pages (following "next" links) until max_reviews blocks are collected.
    blocks: List[str] = []
    seen_blocks = set()
    seen_urls = set()
    page_title = "Web Review Page"
    raw_chars = 0
    clean_chars = 0
    pages = 0
    cur_url: Optional[str] = safe_url
    async with httpx.AsyncClient() as client:
        while cur_url and pages < req.max_pages and len(blocks) < req.max_reviews:
            seen_urls.add(cur_url)
            try:
                html_text = await _fetch_page(client, cur_url)
            except HTTPException:
                if pages == 0:
                    raise
                break
            ex = _extract_website_blocks(html_text)
            if pages == 0:
                page_title = ex["page_title"]
                if re.search(r"sign in|log in|turnstile|captcha|access denied|just a moment|robot|verify you", page_title, re.I) or not ex["blocks"]:
                    raise HTTPException(
                        status_code=422,
                        detail=f"'{page_title}' is behind a login/bot check or renders reviews with JavaScript, so no reviews could be read. Try a page whose reviews are in plain HTML.",
                    )
            pages += 1
            raw_chars += ex["cleaning_summary"]["raw_html_chars"]
            for blk in ex["blocks"]:
                sig = blk[:90].lower()
                if sig not in seen_blocks:
                    seen_blocks.add(sig)
                    blocks.append(blk)
                    clean_chars += len(blk)
            m = _NEXT_RE.search(html_text)
            nxt = next((g for g in m.groups() if g), None) if m else None
            cur_url = None
            if nxt:
                cand = str(httpx.URL(safe_url).join(html.unescape(nxt)))
                if cand not in seen_urls and urlparse(cand).netloc == urlparse(safe_url).netloc:
                    try:
                        cur_url = _validate_public_url(cand)
                    except HTTPException:
                        cur_url = None

    extracted = {
        "page_title": page_title,
        "blocks": blocks,
        "cleaning_summary": {
            "pages_crawled": pages,
            "raw_html_chars": raw_chars,
            "extracted_blocks": len(blocks),
            "cleaned_text_chars": clean_chars,
            "noise_stripped_pct": round(max(0.0, (raw_chars - clean_chars) / raw_chars * 100.0), 1) if raw_chars else 0.0,
        },
    }
    existing_ids = {r["id"] for r in corpus_reviews}
    existing_texts = {r["text"][:80].lower() for r in corpus_reviews}

    added: List[Dict] = []
    for idx, block in enumerate(extracted["blocks"][: req.max_reviews]):
        key = block[:80].lower()
        if key in existing_texts:
            continue
        pred = predict_single(block)
        brand = req.brand if req.brand in BRAND_SUBREDDITS else _infer_brand(f"{extracted['page_title']} {block}")
        rev_id = f"web_{hashlib.md5((safe_url + block[:40]).encode()).hexdigest()[:9]}_{idx}"
        if rev_id in existing_ids:
            continue
        rev = {
            "id": rev_id,
            "brand": brand,
            "device": extracted["page_title"][:48],
            "source": f"Web · {host}",
            "label": 1 if pred["label"] == "Positive" else 0,
            "aspects": pred["aspects"],
            "text": block,
            "live": True,
        }
        corpus_reviews.insert(0, rev)
        existing_ids.add(rev_id)
        existing_texts.add(key)
        added.append(rev)

    del corpus_reviews[MAX_CORPUS:]
    _save_corpus()
    return {
        "url": safe_url,
        "page_title": extracted["page_title"],
        "scraped_count": len(added),
        "total_count": len(corpus_reviews),
        "cleaning_summary": extracted["cleaning_summary"],
        "added": added,
        "reviews": corpus_reviews,
    }


@app.get("/mine")
async def mine_corpus():
    return compute_corpus_mining()
