"""
Builds a local corpus of real songs from the Last.fm API.

For each seed genre/mood tag, fetches candidate tracks, then pulls each
track's real user-contributed tags (and a short bio) so the recommender
has grounded, real-world data to retrieve from instead of a fake catalog.
"""

import json
import os
import time
from typing import Dict, List, Tuple

import requests
from dotenv import load_dotenv

load_dotenv()  # reads LASTFM_API_KEY from a local .env file, if present

LASTFM_API_URL = "http://ws.audioscrobbler.com/2.0/"

GENRE_TAGS = [
    "pop", "rock", "lofi", "jazz", "hip-hop", "edm", "classical", "folk",
    "r&b", "metal", "punk", "reggae", "blues", "ambient", "synthwave", "indie pop",
]
MOOD_TAGS = [
    "chill", "happy", "energetic", "melancholy", "romantic", "angry", "relaxing", "nostalgic",
]
DEFAULT_SEED_TAGS = GENRE_TAGS + MOOD_TAGS


def _as_list(value) -> List:
    """Normalize a Last.fm JSON field that comes back as a single dict (not a list) when there's only one result."""
    if value is None:
        return []
    if isinstance(value, dict):
        return [value]
    return value


def fetch_top_tracks_for_tag(tag: str, api_key: str, limit: int = 15) -> List[Dict[str, str]]:
    """Call Last.fm tag.getTopTracks and return candidate {"title", "artist"} tracks for a genre/mood tag."""
    params = {
        "method": "tag.gettoptracks",
        "tag": tag,
        "api_key": api_key,
        "format": "json",
        "limit": limit,
    }
    response = requests.get(LASTFM_API_URL, params=params, timeout=10)
    response.raise_for_status()
    data = response.json()

    tracks = _as_list(data.get("tracks", {}).get("track"))
    return [{"title": track["name"], "artist": track["artist"]["name"]} for track in tracks]


def fetch_track_tags(title: str, artist: str, api_key: str) -> Dict[str, float]:
    """Call Last.fm track.getTopTags and return {tag_name: weight}, normalized so a track's top tag is ~1.0."""
    params = {
        "method": "track.gettoptags",
        "track": title,
        "artist": artist,
        "api_key": api_key,
        "format": "json",
    }
    response = requests.get(LASTFM_API_URL, params=params, timeout=10)
    response.raise_for_status()
    data = response.json()

    tags = _as_list(data.get("toptags", {}).get("tag"))
    return {tag["name"].lower(): float(tag["count"]) / 100 for tag in tags}


def fetch_track_bio(title: str, artist: str, api_key: str) -> str:
    """Call Last.fm track.getInfo and return a short wiki summary for the track, or "" if none exists."""
    params = {
        "method": "track.getinfo",
        "track": title,
        "artist": artist,
        "api_key": api_key,
        "format": "json",
    }
    response = requests.get(LASTFM_API_URL, params=params, timeout=10)
    response.raise_for_status()
    data = response.json()

    summary = data.get("track", {}).get("wiki", {}).get("summary", "")
    return summary.split("<a href")[0].strip()


def build_corpus(
    seed_tags: List[str],
    api_key: str,
    per_tag_limit: int = 15,
    delay_seconds: float = 0.2,
) -> List[Dict]:
    """Fetch candidates for every seed tag, dedupe them, then attach each track's real tags and bio."""
    candidates: Dict[Tuple[str, str], set] = {}
    for i, tag in enumerate(seed_tags, start=1):
        print(f"[{i}/{len(seed_tags)}] Fetching candidate tracks for tag '{tag}'...")
        for track in fetch_top_tracks_for_tag(tag, api_key, limit=per_tag_limit):
            key = (track["artist"], track["title"])
            candidates.setdefault(key, set()).add(tag)
        time.sleep(delay_seconds)

    print(f"Found {len(candidates)} unique candidate tracks. Fetching real tag data for each...")

    corpus = []
    for i, ((artist, title), seed_tag_set) in enumerate(candidates.items(), start=1):
        print(f"  [{i}/{len(candidates)}] {artist} - {title}")
        tags = fetch_track_tags(title, artist, api_key)
        time.sleep(delay_seconds)
        if not tags:
            print("    Skipping (no real tag data on Last.fm)")
            continue  # no real tag data to ground recommendations in, so skip this track

        bio = fetch_track_bio(title, artist, api_key)
        time.sleep(delay_seconds)

        corpus.append({
            "title": title,
            "artist": artist,
            "tags": tags,
            "seed_tags": sorted(seed_tag_set),
            "bio": bio,
        })
    return corpus


def save_corpus(corpus: List[Dict], path: str) -> None:
    """Write the corpus to a local JSON file, creating parent directories if needed."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(corpus, f, indent=2, ensure_ascii=False)


def main() -> None:
    """Build the corpus from DEFAULT_SEED_TAGS using LASTFM_API_KEY and save it to data/songs_real.json."""
    api_key = os.environ.get("LASTFM_API_KEY")
    if not api_key:
        raise RuntimeError("Set the LASTFM_API_KEY environment variable before running this script.")

    print(f"Building corpus from {len(DEFAULT_SEED_TAGS)} seed tags — this can take a few minutes...")
    corpus = build_corpus(DEFAULT_SEED_TAGS, api_key)
    save_corpus(corpus, "data/songs_real.json")
    print(f"Saved {len(corpus)} real songs to data/songs_real.json")


if __name__ == "__main__":
    main()
