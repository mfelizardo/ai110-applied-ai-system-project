import csv
import json
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass, field

@dataclass
class Song:
    """
    Represents a real song from the Last.fm-backed corpus.
    Required by tests/test_recommender.py
    """
    title: str
    artist: str
    tags: Dict[str, float]
    seed_tags: List[str] = field(default_factory=list)
    bio: str = ""

@dataclass
class UserProfile:
    """
    Represents a user's taste preferences.
    Required by tests/test_recommender.py
    """
    favorite_genre: str = ""
    favorite_mood: str = ""
    favorite_artists: List[str] = field(default_factory=list)
    disliked_tags: List[str] = field(default_factory=list)

def load_corpus(path: str) -> List[Song]:
    """Load the real-song corpus JSON into a list of Song objects."""
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    return [Song(**entry) for entry in raw]

ARTIST_MATCH_BONUS = 2.0
PARTIAL_TAG_WEIGHT = 0.5  # applied to substring matches, vs. full weight for exact matches

def expand_to_tag_terms(user: UserProfile) -> set:
    """Flatten a UserProfile's genre/mood into lowercase terms to match against a song's tags."""
    return {t.lower() for t in (user.favorite_genre, user.favorite_mood) if t}

def score_by_tags(user: UserProfile, song: Song) -> Tuple[float, List[str]]:
    """Score a song by tag overlap (exact + partial) and an artist-name match, penalized by disliked tags/artists."""
    score = 0.0
    reasons: List[str] = []
    pref_terms = expand_to_tag_terms(user)

    for tag, weight in song.tags.items():
        if tag in pref_terms:
            score += weight
            reasons.append(f"tag match: {tag}")
        elif any(term in tag or tag in term for term in pref_terms):
            score += weight * PARTIAL_TAG_WEIGHT
            reasons.append(f"partial tag match: {tag}")

    favorite_artists = {a.lower() for a in user.favorite_artists}
    if song.artist.lower() in favorite_artists:
        score += ARTIST_MATCH_BONUS
        reasons.append(f"favorite artist ({song.artist})")

    disliked = {t.lower() for t in user.disliked_tags}
    for tag, weight in song.tags.items():
        if tag in disliked:
            score -= weight
            reasons.append(f"disliked tag: {tag}")
    if song.artist.lower() in disliked:
        score -= ARTIST_MATCH_BONUS
        reasons.append(f"disliked artist ({song.artist})")

    return score, reasons

class Recommender:
    """
    OOP implementation of the recommendation logic.
    Required by tests/test_recommender.py
    """
    def __init__(self, songs: List[Song]):
        self.songs = songs

    def recommend(self, user: UserProfile, k: int = 5) -> List[Song]:
        """Score every song against the user's profile and return the top k, highest score first."""
        scored = [(song, score_by_tags(user, song)[0]) for song in self.songs]
        scored.sort(key=lambda pair: pair[1], reverse=True)
        return [song for song, _ in scored[:k]]

    def explain_recommendation(self, user: UserProfile, song: Song) -> str:
        """Return a human-readable reason for how this song scored against the user's profile."""
        _, reasons = score_by_tags(user, song)
        return "; ".join(reasons) if reasons else "no strong matches"

def load_songs(csv_path: str) -> List[Dict]:
    """Load songs from a CSV file into a list of dicts, converting numeric fields to int/float."""
    int_fields = {"id"}
    float_fields = {"energy", "tempo_bpm", "valence", "danceability", "acousticness"}

    songs = []
    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            for field in int_fields:
                row[field] = int(row[field])
            for field in float_fields:
                row[field] = float(row[field])
            songs.append(row)
    return songs

GENRE_WEIGHT = 25.0
MOOD_WEIGHT = 25.0
ENERGY_WEIGHT = 30.0
ACOUSTIC_WEIGHT = 20.0

def score_song(user_prefs: Dict, song: Dict) -> Tuple[float, List[str]]:
    """Score a song against user_prefs: genre match (+25), mood match (+25), energy closeness (+30 max), acousticness fit (+20 max); returns (score, reasons)."""
    score = 0.0
    reasons: List[str] = []

    favorite_genre = user_prefs.get("genre")
    if favorite_genre and song.get("genre") == favorite_genre:
        score += GENRE_WEIGHT
        reasons.append(f"genre match ({favorite_genre}) (+{GENRE_WEIGHT:.1f})")

    favorite_mood = user_prefs.get("mood")
    if favorite_mood and song.get("mood") == favorite_mood:
        score += MOOD_WEIGHT
        reasons.append(f"mood match ({favorite_mood}) (+{MOOD_WEIGHT:.1f})")

    target_energy = user_prefs.get("energy")
    if target_energy is not None:
        energy_diff = min(abs(song.get("energy", 0.0) - target_energy), 1.0)
        energy_points = ENERGY_WEIGHT * (1 - energy_diff)
        score += energy_points
        reasons.append(f"energy closeness (+{energy_points:.1f})")

    likes_acoustic = user_prefs.get("likes_acoustic")
    if likes_acoustic is not None:
        acousticness = song.get("acousticness", 0.0)
        acoustic_points = ACOUSTIC_WEIGHT * (acousticness if likes_acoustic else 1 - acousticness)
        score += acoustic_points
        reasons.append(f"acousticness fit (+{acoustic_points:.1f})")

    return score, reasons

def recommend_songs(user_prefs: Dict, songs: List[Dict], k: int = 5) -> List[Tuple[Dict, float, str]]:
    """Score every song against user_prefs and return the top k as (song, score, explanation), sorted highest first."""
    scored = [
        (song, score, "; ".join(reasons) if reasons else "no strong matches")
        for song in songs
        for score, reasons in [score_song(user_prefs, song)]
    ]
    return sorted(scored, key=lambda entry: entry[1], reverse=True)[:k]
