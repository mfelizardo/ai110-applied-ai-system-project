from unittest.mock import Mock

from src.generator import SongExplanation
from src.main import (
    build_manual_profile,
    choose_mode,
    gather_manual_profile,
    get_profile_via_llm,
    parse_comma_list,
    run_pipeline,
)
from src.profile_extractor import ProfileExtractionResult
from src.recommender import Song, UserProfile


def make_songs():
    return [
        Song(title="Sunny Pop Anthem", artist="Test Pop Artist", tags={"pop": 1.0}),
        Song(title="Late Night Lofi", artist="Test Lofi Artist", tags={"lofi": 1.0}),
    ]


def make_input_fn(responses):
    """Return a callable that yields each canned response in order, ignoring the prompt text."""
    it = iter(responses)
    return lambda prompt="": next(it)


def test_parse_comma_list_splits_and_trims_whitespace():
    assert parse_comma_list("Tame Impala,  MGMT ,") == ["Tame Impala", "MGMT"]


def test_parse_comma_list_handles_blank_string():
    assert parse_comma_list("") == []


def test_build_manual_profile_trims_and_builds_profile():
    profile = build_manual_profile(" pop ", " happy ", "Tame Impala, MGMT", " sad ")

    assert profile.favorite_genre == "pop"
    assert profile.favorite_mood == "happy"
    assert profile.favorite_artists == ["Tame Impala", "MGMT"]
    assert profile.disliked_tags == ["sad"]


def test_gather_manual_profile_calls_inputs_in_order_and_builds_profile():
    input_fn = make_input_fn(["pop", "happy", "Tame Impala, MGMT", "sad"])

    profile = gather_manual_profile(input_fn=input_fn)

    assert profile == UserProfile(
        favorite_genre="pop",
        favorite_mood="happy",
        favorite_artists=["Tame Impala", "MGMT"],
        disliked_tags=["sad"],
    )


def test_choose_mode_returns_manual_on_1():
    assert choose_mode(input_fn=make_input_fn(["1"])) == "manual"


def test_choose_mode_returns_llm_on_2():
    assert choose_mode(input_fn=make_input_fn(["2"])) == "llm"


def test_choose_mode_reprompts_on_invalid_choice(capsys):
    result = choose_mode(input_fn=make_input_fn(["banana", "2"]))

    assert result == "llm"
    assert "Please enter 1 or 2." in capsys.readouterr().out


def test_get_profile_via_llm_returns_profile_on_first_success(monkeypatch):
    profile = UserProfile(favorite_genre="pop")
    monkeypatch.setattr(
        "src.main.extract_user_profile",
        Mock(return_value=ProfileExtractionResult(profile=profile, needs_clarification=False)),
    )

    result = get_profile_via_llm("fake-key", input_fn=make_input_fn(["I like pop"]))

    assert result is profile


def test_get_profile_via_llm_reprompts_on_clarification(monkeypatch, capsys):
    profile = UserProfile(favorite_genre="pop")
    mock_extract = Mock(
        side_effect=[
            ProfileExtractionResult(profile=None, needs_clarification=True, message="Please tell me about music."),
            ProfileExtractionResult(profile=profile, needs_clarification=False),
        ]
    )
    monkeypatch.setattr("src.main.extract_user_profile", mock_extract)

    result = get_profile_via_llm("fake-key", input_fn=make_input_fn(["What's the capital of France?", "I like pop"]))

    assert result is profile
    assert mock_extract.call_count == 2
    assert "Please tell me about music." in capsys.readouterr().out


def test_get_profile_via_llm_returns_none_when_user_quits(monkeypatch):
    monkeypatch.setattr("src.main.extract_user_profile", Mock())

    result = get_profile_via_llm("fake-key", input_fn=make_input_fn(["quit"]))

    assert result is None


def test_get_profile_via_llm_propagates_exception_from_extract(monkeypatch):
    monkeypatch.setattr("src.main.extract_user_profile", Mock(side_effect=RuntimeError("API down")))

    try:
        get_profile_via_llm("fake-key", input_fn=make_input_fn(["I like pop"]))
        assert False, "expected RuntimeError to propagate"
    except RuntimeError:
        pass


def test_run_pipeline_manual_mode_chosen_skips_llm_calls_even_with_api_key(monkeypatch, capsys):
    # Confirms the user can pick manual mode explicitly without touching their API key.
    mock_extract = Mock()
    mock_generate = Mock()
    monkeypatch.setattr("src.main.extract_user_profile", mock_extract)
    monkeypatch.setattr("src.main.generate_explanations", mock_generate)
    input_fn = make_input_fn(["1", "pop", "happy", "", ""])

    run_pipeline(make_songs(), api_key="fake-key", input_fn=input_fn)

    mock_extract.assert_not_called()
    mock_generate.assert_not_called()
    out = capsys.readouterr().out
    assert "Sunny Pop Anthem - Test Pop Artist" in out
    # Late Night Lofi has zero tag overlap with "pop"/"happy" (score 0.0),
    # so MIN_SCORE filters it out rather than padding results out to k.
    assert "Late Night Lofi - Test Lofi Artist" not in out


def test_run_pipeline_llm_mode_chosen_without_api_key_falls_back_to_manual(monkeypatch, capsys):
    mock_extract = Mock()
    mock_generate = Mock()
    monkeypatch.setattr("src.main.extract_user_profile", mock_extract)
    monkeypatch.setattr("src.main.generate_explanations", mock_generate)
    input_fn = make_input_fn(["2", "pop", "happy", "", ""])

    run_pipeline(make_songs(), api_key=None, input_fn=input_fn)

    mock_extract.assert_not_called()
    mock_generate.assert_not_called()
    out = capsys.readouterr().out
    assert "GEMINI_API_KEY not set" in out
    assert "Sunny Pop Anthem - Test Pop Artist" in out


def test_run_pipeline_falls_back_to_manual_on_extraction_exception(monkeypatch, capsys):
    monkeypatch.setattr("src.main.extract_user_profile", Mock(side_effect=RuntimeError("API down")))
    mock_generate = Mock()
    monkeypatch.setattr("src.main.generate_explanations", mock_generate)
    input_fn = make_input_fn(["2", "I like pop", "pop", "happy", "", ""])

    run_pipeline(make_songs(), api_key="fake-key", input_fn=input_fn)

    mock_generate.assert_not_called()
    out = capsys.readouterr().out
    assert "Warning: profile extraction failed" in out
    assert "Sunny Pop Anthem - Test Pop Artist" in out


def test_run_pipeline_falls_back_to_plain_output_on_generation_exception(monkeypatch, capsys):
    profile = UserProfile(favorite_genre="pop")
    mock_extract = Mock(return_value=ProfileExtractionResult(profile=profile, needs_clarification=False))
    monkeypatch.setattr("src.main.extract_user_profile", mock_extract)
    monkeypatch.setattr("src.main.generate_explanations", Mock(side_effect=RuntimeError("API down")))
    input_fn = make_input_fn(["2", "I like pop"])

    run_pipeline(make_songs(), api_key="fake-key", input_fn=input_fn)

    assert mock_extract.call_count == 1
    out = capsys.readouterr().out
    assert "Warning: explanation generation failed" in out
    assert "Sunny Pop Anthem - Test Pop Artist" in out


def test_run_pipeline_llm_mode_prints_grounded_explanations(monkeypatch, capsys):
    songs = make_songs()
    profile = UserProfile(favorite_genre="pop")
    monkeypatch.setattr(
        "src.main.extract_user_profile",
        Mock(return_value=ProfileExtractionResult(profile=profile, needs_clarification=False)),
    )
    monkeypatch.setattr(
        "src.main.generate_explanations",
        Mock(return_value=[SongExplanation(song=songs[0], explanation="Because you love pop!")]),
    )
    input_fn = make_input_fn(["2", "I like pop"])

    run_pipeline(songs, api_key="fake-key", input_fn=input_fn, k=1)

    out = capsys.readouterr().out
    assert "Sunny Pop Anthem - Test Pop Artist" in out
    assert "Because you love pop!" in out


def test_run_pipeline_exits_cleanly_when_user_quits_clarification_loop(monkeypatch, capsys):
    mock_extract = Mock()
    mock_generate = Mock()
    monkeypatch.setattr("src.main.extract_user_profile", mock_extract)
    monkeypatch.setattr("src.main.generate_explanations", mock_generate)
    input_fn = make_input_fn(["2", "quit"])

    run_pipeline(make_songs(), api_key="fake-key", input_fn=input_fn)

    mock_extract.assert_not_called()
    mock_generate.assert_not_called()
    out = capsys.readouterr().out
    assert "No profile provided" in out
    assert "Sunny Pop Anthem" not in out
