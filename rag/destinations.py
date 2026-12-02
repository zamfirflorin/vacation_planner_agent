"""Cele 10 destinații din cerinte proiect.md (§4) — metadate pentru filtrare RAG."""

from __future__ import annotations

DESTINATIONS: dict[str, dict[str, str]] = {
    "paris": {
        "title": "Paris",
        "url": "https://en.wikivoyage.org/wiki/Paris",
    },
    "rome": {
        "title": "Rome",
        "url": "https://en.wikivoyage.org/wiki/Rome",
    },
    "barcelona": {
        "title": "Barcelona",
        "url": "https://en.wikivoyage.org/wiki/Barcelona",
    },
    "london": {
        "title": "London",
        "url": "https://en.wikivoyage.org/wiki/London",
    },
    "new_york_city": {
        "title": "New York City",
        "url": "https://en.wikivoyage.org/wiki/New_York_City",
    },
    "tokyo": {
        "title": "Tokyo",
        "url": "https://en.wikivoyage.org/wiki/Tokyo",
    },
    "bangkok": {
        "title": "Bangkok",
        "url": "https://en.wikivoyage.org/wiki/Bangkok",
    },
    "dubai": {
        "title": "Dubai",
        "url": "https://en.wikivoyage.org/wiki/Dubai",
    },
    "sydney": {
        "title": "Sydney",
        "url": "https://en.wikivoyage.org/wiki/Sydney",
    },
    "cairo": {
        "title": "Cairo",
        "url": "https://en.wikivoyage.org/wiki/Cairo",
    },
}

# aliasuri libere → cheie canonică
ALIASES: dict[str, str] = {
    "paris": "paris",
    "roma": "rome",
    "rome": "rome",
    "barcelona": "barcelona",
    "london": "london",
    "londra": "london",
    "new york": "new_york_city",
    "new york city": "new_york_city",
    "nyc": "new_york_city",
    "tokyo": "tokyo",
    "bangkok": "bangkok",
    "dubai": "dubai",
    "sydney": "sydney",
    "cairo": "cairo",
    "egipt": "cairo",
    "egypt": "cairo",
}


def normalize_destination(text: str | None) -> str | None:
    if not text:
        return None
    t = text.strip().lower()
    if t in ALIASES:
        return ALIASES[t]
    for alias, key in ALIASES.items():
        if alias in t:
            return key
    return None
