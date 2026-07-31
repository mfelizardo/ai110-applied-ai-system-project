from src.generator import SongExplanation
from src.grounding_check import (
    check_all_grounded,
    check_grounding,
    extract_candidate_claims,
)
from src.recommender import Song


def make_song(**overrides):
    defaults = dict(
        title="Sunny Pop Anthem",
        artist="Test Pop Artist",
        tags={"pop": 1.0, "happy": 0.8},
        bio="An upbeat pop track produced by Max Martin about summer love.",
    )
    defaults.update(overrides)
    return Song(**defaults)


# --- extract_candidate_claims -----------------------------------------------

def test_extract_candidate_claims_finds_multiword_capitalized_phrase():
    assert "Grammy Award" in extract_candidate_claims("This won a Grammy Award for Best Pop Vocal.")


def test_extract_candidate_claims_ignores_lone_sentence_initial_capital():
    candidates = extract_candidate_claims("This is a great chill pop track.")
    assert candidates == []


def test_extract_candidate_claims_finds_keyword_regardless_of_case():
    candidates = extract_candidate_claims("it topped the billboard hot 100 chart and went platinum")
    assert "billboard hot 100" in candidates
    assert "platinum" in candidates


def test_extract_candidate_claims_finds_chart_position_shorthand():
    assert "#1" in extract_candidate_claims("It debuted at #1 on the chart.")


def test_extract_candidate_claims_finds_bare_year():
    assert "1996" in extract_candidate_claims("It was originally released in 1996.")


# --- check_grounding / check_all_grounded -----------------------------------

def test_check_grounding_passes_clean_explanation_citing_real_tags_and_bio():
    song = make_song()
    explanation = "This upbeat pop track fits your happy mood, produced by Max Martin."

    result = check_grounding(1, explanation, song)

    assert result.is_grounded is True
    assert result.flagged_terms == []


def test_check_grounding_flags_invented_award_not_in_context():
    song = make_song()
    explanation = "This track won a Grammy Award, which matches your taste in pop."

    result = check_grounding(1, explanation, song)

    assert result.is_grounded is False
    assert "Grammy Award" in result.flagged_terms


def test_check_grounding_passes_paraphrase_of_actual_bio_text():
    song = make_song(bio="This track was praised by Rolling Stone for its production.")
    explanation = "Rolling Stone praised this song's production, a good fit for your taste."

    result = check_grounding(1, explanation, song)

    assert result.is_grounded is True


def test_check_grounding_does_not_flag_the_songs_own_title_or_artist():
    song = make_song(title="Sunny Pop Anthem", artist="Test Pop Artist")
    explanation = "Sunny Pop Anthem by Test Pop Artist is a great match for your happy pop mood."

    result = check_grounding(1, explanation, song)

    assert result.is_grounded is True


def test_check_grounding_handles_empty_bio_and_tags_with_no_candidates():
    song = make_song(tags={}, bio="")
    explanation = "This song matches your taste in a subtle way."

    result = check_grounding(1, explanation, song)

    assert result.is_grounded is True
    assert result.flagged_terms == []


def test_check_grounding_flags_claim_when_bio_and_tags_are_empty():
    song = make_song(tags={}, bio="")
    explanation = "This won a Grammy Award."

    result = check_grounding(1, explanation, song)

    assert result.is_grounded is False
    assert result.flagged_terms == ["Grammy Award"]


def test_check_all_grounded_returns_one_result_per_explanation_in_order():
    songs = [
        make_song(title="Song A", artist="Artist A"),
        make_song(title="Song B", artist="Artist B", bio=""),
    ]
    explanations = [
        SongExplanation(song=songs[0], explanation="Song A by Artist A fits your pop taste."),
        SongExplanation(song=songs[1], explanation="This one won a Grammy Award."),
    ]

    results = check_all_grounded(explanations)

    assert [r.song_index for r in results] == [1, 2]
    assert results[0].is_grounded is True
    assert results[1].is_grounded is False
    assert "Grammy Award" in results[1].flagged_terms
