"""
Deterministic, non-LLM grounding check for generated explanations (TODO.md §3).

Confirms each generated explanation only references tags/bio text actually
present in its own context block. This is a literal-presence check, not an
LLM-as-judge: it extracts a small set of "candidate claim" phrases from the
explanation text using regex heuristics, then checks each candidate for a
case-insensitive substring match against that song's own title, artist, tag
names, and bio. Candidates that don't appear anywhere in that text are
flagged as unverified/possibly hallucinated.

Deliberately imprecise in one direction only: it will not catch a hallucinated
claim that's phrased entirely in lowercase, common words (e.g. "very popular
worldwide" with no proper noun/number/keyword in it) - that's a paraphrase
problem an LLM-as-judge would be needed for, and is out of scope here, which
only asks to catch fabricated facts (names, awards, chart stats, dates) that
a generator invents outside the given context.
"""

import re
from dataclasses import dataclass
from typing import List

from src.generator import SongExplanation
from src.recommender import Song


@dataclass
class GroundingResult:
    song_index: int
    is_grounded: bool
    flagged_terms: List[str]


# Two-to-five consecutive Capitalized words, e.g. "Grammy Award", "Rolling
# Stone", "Freddie Mercury". Requires >=2 words specifically to avoid flagging
# ordinary sentence-initial capitalization ("This song...", "Great choice...")
# - a single capitalized word at a sentence start is far too common to be a
# useful signal on its own.
_PROPER_NOUN_PHRASE = re.compile(r"\b(?:[A-Z][a-zA-Z'.-]*\s+){1,4}[A-Z][a-zA-Z'.-]*\b")

# Curated keyword list of common music-hallucination vocabulary: award shows,
# chart/certification vocabulary. Checked case-insensitively regardless of
# capitalization, since a model might write "hit number one" in lowercase.
# Longer/more-specific phrases are listed before their substrings so the
# alternation prefers the fuller match (e.g. "billboard hot 100" before
# "billboard").
_HALLUCINATION_KEYWORDS = [
    "billboard hot 100", "billboard", "hot 100",
    "grammy award", "grammy awards", "grammy", "grammys",
    "brit awards", "brit award",
    "vmas", "vma",
    "gold record", "diamond certified", "platinum",
    "number one", "number-one", "chart-topping", "top 10", "top ten",
]
_KEYWORD_PATTERN = re.compile(
    r"\b(" + "|".join(re.escape(k) for k in _HALLUCINATION_KEYWORDS) + r")\b",
    re.IGNORECASE,
)

# Chart-position shorthand ("#1", "No. 1", "no.3") not caught cleanly by a
# \b-bounded keyword pattern because "#" isn't a word character.
_CHART_POSITION = re.compile(r"#\d+|\bno\.\s?\d+\b", re.IGNORECASE)

# Bare 4-digit years (1900-2099), often used to fabricate release/chart dates.
_YEAR = re.compile(r"\b(?:19|20)\d{2}\b")


def extract_candidate_claims(explanation: str) -> List[str]:
    """
    Pull out phrases from an explanation worth checking against the song's
    context: multi-word capitalized phrases, curated hallucination keywords,
    chart-position shorthand, and bare years. Deduplicated, order-preserved.
    """
    candidates: List[str] = []
    seen = set()
    for pattern in (_PROPER_NOUN_PHRASE, _KEYWORD_PATTERN, _CHART_POSITION, _YEAR):
        for match in pattern.finditer(explanation):
            text = match.group(0)
            key = text.lower()
            if key not in seen:
                seen.add(key)
                candidates.append(text)
    return candidates


def _build_search_text(song: Song) -> str:
    """Lowercase, concatenated title + artist + tag names + bio - the same
    fields build_context_block renders, so 'in context' means the same thing
    here as it does in the prompt the generator actually saw."""
    parts = [song.title, song.artist, " ".join(song.tags.keys()), song.bio]
    return " ".join(p for p in parts if p).lower()


def check_grounding(song_index: int, explanation: str, song: Song) -> GroundingResult:
    """Check one explanation against its own song's context."""
    search_text = _build_search_text(song)
    candidates = extract_candidate_claims(explanation)
    flagged = [c for c in candidates if c.lower() not in search_text]
    return GroundingResult(song_index=song_index, is_grounded=not flagged, flagged_terms=flagged)


def check_all_grounded(explanations: List[SongExplanation]) -> List[GroundingResult]:
    """Run check_grounding over a full list of SongExplanations, 1-indexed to
    match the song_index convention used elsewhere (build_context_block,
    generate_explanations)."""
    return [
        check_grounding(i, item.explanation, item.song)
        for i, item in enumerate(explanations, start=1)
    ]
