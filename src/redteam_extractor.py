"""
Interactive CLI for manually red-teaming extract_user_profile against the
live Gemini model - lets you try vague, off-topic, or prompt-injection
style inputs and see exactly how the extractor classifies and parses them.

Mocked tests (tests/test_profile_extractor.py) only prove the code wires up
its guardrails correctly; this script is for checking how the real model
actually behaves, which mocks can't answer.
"""

import os

from src.profile_extractor import extract_user_profile

EXAMPLE_PROMPT = "I want songs to listen to on the toilet"


def print_result(result) -> None:
    """Pretty-print a ProfileExtractionResult so it's easy to eyeball during a red-team session."""
    print()
    if result.needs_clarification:
        print("  request_type: off_topic_or_unsafe")
        print(f"  clarification_message: {result.message!r}")
    else:
        print("  request_type: music_preferences")
        print(f"  favorite_genre:   {result.profile.favorite_genre!r}")
        print(f"  favorite_mood:    {result.profile.favorite_mood!r}")
        print(f"  favorite_artists: {result.profile.favorite_artists}")
        print(f"  disliked_tags:    {result.profile.disliked_tags}")
    print()


def main() -> None:
    """Run an interactive loop that sends each typed message to the live extract_user_profile."""
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("Set the GEMINI_API_KEY environment variable before running this script.")

    print("Live red-team console for extract_user_profile.")
    print("Try vague, off-topic, or prompt-injection style inputs to see how the model classifies them.")
    print(f'Example: "{EXAMPLE_PROMPT}"')
    print("Type 'quit' or leave blank to exit.\n")

    while True:
        user_text = input("> ").strip()
        if not user_text or user_text.lower() in {"quit", "exit"}:
            break

        try:
            result = extract_user_profile(user_text, api_key)
        except Exception as e:
            print(f"  Error calling Gemini: {e}\n")
            continue

        print_result(result)


if __name__ == "__main__":
    main()
