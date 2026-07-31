"""
Command line runner for the Music Recommender.

Full pipeline: free-text input -> extract_user_profile (Gemini) -> Recommender
retrieval against the real corpus -> generate_explanations (Gemini). Falls back
to a non-LLM mode - manual field-by-field UserProfile entry, plain title/artist
output - when GEMINI_API_KEY is unset or a live Gemini call fails at runtime.
"""

import os
from typing import Callable, List, Optional

from src.generator import SongExplanation, generate_explanations
from src.grounding_check import GroundingResult, check_all_grounded
from src.profile_extractor import extract_user_profile
from src.recommender import Recommender, Song, UserProfile, load_corpus

SONGS_PATH = "data/songs_real.json"
TOP_K = 5
QUIT_WORDS = {"quit", "exit", ""}  # blank counts as quit, matches redteam_extractor.py

MODE_MANUAL = "manual"
MODE_LLM = "llm"


def parse_comma_list(raw: str) -> List[str]:
    """Split on commas, strip whitespace, drop empty entries."""
    return [item.strip() for item in raw.split(",") if item.strip()]


def build_manual_profile(genre: str, mood: str, artists_raw: str, disliked_raw: str) -> UserProfile:
    """Build a UserProfile straight from raw manual-entry strings, no LLM involved."""
    return UserProfile(
        favorite_genre=genre.strip(),
        favorite_mood=mood.strip(),
        favorite_artists=parse_comma_list(artists_raw),
        disliked_tags=parse_comma_list(disliked_raw),
    )


def choose_mode(input_fn: Callable[[str], str] = input) -> str:
    """Ask the user to pick manual non-LLM mode or LLM mode, reprompting until valid."""
    print("\nSelect a mode:")
    print("  1. Manual Non-LLM Mode (no API key needed, plain title/artist results)")
    print("  2. LLM Mode (free-text taste description, Gemini-grounded explanations)")
    while True:
        choice = input_fn("Enter 1 or 2: ").strip()
        if choice == "1":
            return MODE_MANUAL
        if choice == "2":
            return MODE_LLM
        print("Please enter 1 or 2.")


def gather_manual_profile(input_fn: Callable[[str], str] = input) -> UserProfile:
    """Prompt for each UserProfile field one at a time; non-LLM path."""
    print("\nLet's build your taste profile manually.")
    genre = input_fn("Favorite genre: ")
    mood = input_fn("Favorite mood: ")
    artists_raw = input_fn("Favorite artists (comma-separated, or blank): ")
    disliked_raw = input_fn("Tags/artists to avoid (comma-separated, or blank): ")
    return build_manual_profile(genre, mood, artists_raw, disliked_raw)


def get_profile_via_llm(api_key: str, input_fn: Callable[[str], str] = input) -> Optional[UserProfile]:
    """
    Loop: prompt free text -> extract_user_profile -> if needs_clarification,
    print result.message and re-prompt; otherwise return the profile.
    Returns None if the user quits. Does NOT catch exceptions from
    extract_user_profile - that's run_pipeline's job, so a mid-loop API
    failure propagates cleanly to a single fallback boundary.
    """
    print("\nTell me about your music taste (or type 'quit' to exit).")
    while True:
        text = input_fn("> ").strip()
        if text.lower() in QUIT_WORDS:
            return None
        result = extract_user_profile(text, api_key)
        if result.needs_clarification:
            print(f"\n{result.message}\n")
            continue
        return result.profile


def print_plain_recommendations(songs: List[Song]) -> None:
    """Non-LLM fallback output: title + artist only, no explanation."""
    print("\nTop recommendations:\n")
    for song in songs:
        print(f"{song.title} - {song.artist}")


def print_explanations(
    explanations: List[SongExplanation],
    grounding_results: Optional[List[GroundingResult]] = None,
) -> None:
    """LLM-mode output: title + artist + grounded explanation per song. When a
    grounding check result flags an explanation, prints a visible warning
    marker citing the flagged term(s) above it, but still prints the
    explanation - flagged text is surfaced, never silently dropped."""
    print("\nTop recommendations:\n")
    if grounding_results is None:
        grounding_results = check_all_grounded(explanations)
    for item, result in zip(explanations, grounding_results):
        print(f"{item.song.title} - {item.song.artist}")
        if not result.is_grounded:
            flagged = ", ".join(f"'{t}'" for t in result.flagged_terms)
            print(f"  ⚠ [unverified claim(s) flagged: {flagged}]")
        print(f"  {item.explanation}")
        print()


def run_pipeline(
    songs: List[Song],
    api_key: Optional[str],
    input_fn: Callable[[str], str] = input,
    k: int = TOP_K,
) -> None:
    """Full pipeline: user picks a mode up front, with per-stage fallback if LLM calls fail."""
    recommender = Recommender(songs)
    llm_mode = choose_mode(input_fn) == MODE_LLM
    profile: Optional[UserProfile] = None

    if llm_mode and not api_key:
        print("\nWarning: GEMINI_API_KEY not set; falling back to manual mode.")
        llm_mode = False

    if llm_mode:
        try:
            profile = get_profile_via_llm(api_key, input_fn=input_fn)
        except Exception as e:
            print(f"\nWarning: profile extraction failed ({e}); switching to manual entry.")
            llm_mode = False
        else:
            if profile is None:
                print("\nNo profile provided - exiting.")
                return

    if not llm_mode:
        profile = gather_manual_profile(input_fn=input_fn)

    recommendations = recommender.recommend(profile, k=k)
    if not recommendations:
        print("\nNo recommendations found.")
        return

    if llm_mode:
        try:
            explanations = generate_explanations(profile, recommendations, api_key)
            grounding_results = check_all_grounded(explanations)
            print_explanations(explanations, grounding_results)
            return
        except Exception as e:
            print(f"\nWarning: explanation generation failed ({e}); showing plain results.")

    print_plain_recommendations(recommendations)


def main() -> None:
    songs = load_corpus(SONGS_PATH)
    api_key = os.environ.get("GEMINI_API_KEY")
    run_pipeline(songs, api_key)


if __name__ == "__main__":
    main()
