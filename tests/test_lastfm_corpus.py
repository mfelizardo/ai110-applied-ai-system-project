from unittest.mock import Mock

from src.lastfm_corpus import (
    _as_list,
    build_corpus,
    fetch_top_tracks_for_tag,
    fetch_track_tags,
)


def make_response(json_data):
    """Build a fake requests.Response whose .json() returns fixed data and whose raise_for_status() is a no-op."""
    response = Mock()
    response.json.return_value = json_data
    response.raise_for_status.return_value = None
    return response


def test_as_list_wraps_single_dict():
    assert _as_list({"name": "solo"}) == [{"name": "solo"}]


def test_as_list_passes_through_list():
    items = [{"name": "a"}, {"name": "b"}]
    assert _as_list(items) == items


def test_as_list_handles_none():
    assert _as_list(None) == []


def test_fetch_top_tracks_for_tag_parses_multiple_tracks(monkeypatch):
    data = {
        "tracks": {
            "track": [
                {"name": "Song A", "artist": {"name": "Artist A"}},
                {"name": "Song B", "artist": {"name": "Artist B"}},
            ]
        }
    }
    monkeypatch.setattr("src.lastfm_corpus.requests.get", lambda *a, **k: make_response(data))

    tracks = fetch_top_tracks_for_tag("lofi", api_key="fake-key")

    assert tracks == [
        {"title": "Song A", "artist": "Artist A"},
        {"title": "Song B", "artist": "Artist B"},
    ]


def test_fetch_top_tracks_for_tag_handles_single_track_quirk(monkeypatch):
    # Last.fm returns a bare dict instead of a one-item list when there's only one result.
    data = {"tracks": {"track": {"name": "Only Song", "artist": {"name": "Solo Artist"}}}}
    monkeypatch.setattr("src.lastfm_corpus.requests.get", lambda *a, **k: make_response(data))

    tracks = fetch_top_tracks_for_tag("obscure-tag", api_key="fake-key")

    assert tracks == [{"title": "Only Song", "artist": "Solo Artist"}]


def test_fetch_track_tags_normalizes_weight_to_top_tag(monkeypatch):
    data = {
        "toptags": {
            "tag": [
                {"name": "Hard Rock", "count": 100},
                {"name": "Rock", "count": 58},
                {"name": "Metal", "count": 11},
            ]
        }
    }
    monkeypatch.setattr("src.lastfm_corpus.requests.get", lambda *a, **k: make_response(data))

    tags = fetch_track_tags("Hells Bells", "AC/DC", api_key="fake-key")

    assert tags == {"hard rock": 1.0, "rock": 0.58, "metal": 0.11}


def test_fetch_track_tags_returns_empty_dict_when_no_tags(monkeypatch):
    monkeypatch.setattr("src.lastfm_corpus.requests.get", lambda *a, **k: make_response({"toptags": {}}))

    assert fetch_track_tags("Unknown", "Nobody", api_key="fake-key") == {}


def test_build_corpus_dedupes_tracks_seen_under_multiple_seed_tags(monkeypatch):
    def fake_fetch_top_tracks(tag, api_key, limit=15):
        if tag == "lofi":
            return [{"title": "Overlap Song", "artist": "Shared Artist"}]
        if tag == "chill":
            return [
                {"title": "Overlap Song", "artist": "Shared Artist"},
                {"title": "Only Chill", "artist": "Chill Artist"},
            ]
        return []

    def fake_fetch_tags(title, artist, api_key):
        return {"lofi": 1.0} if title == "Overlap Song" else {"chill": 0.8}

    monkeypatch.setattr("src.lastfm_corpus.fetch_top_tracks_for_tag", fake_fetch_top_tracks)
    monkeypatch.setattr("src.lastfm_corpus.fetch_track_tags", fake_fetch_tags)
    monkeypatch.setattr("src.lastfm_corpus.fetch_track_bio", lambda title, artist, api_key: "a real bio")

    corpus = build_corpus(["lofi", "chill"], api_key="fake-key", delay_seconds=0)

    by_title = {entry["title"]: entry for entry in corpus}
    assert len(corpus) == 2
    assert by_title["Overlap Song"]["seed_tags"] == ["chill", "lofi"]
    assert by_title["Only Chill"]["seed_tags"] == ["chill"]


def test_build_corpus_skips_tracks_with_no_real_tags(monkeypatch):
    monkeypatch.setattr(
        "src.lastfm_corpus.fetch_top_tracks_for_tag",
        lambda tag, api_key, limit=15: [{"title": "No Tags Song", "artist": "Ghost Artist"}],
    )
    monkeypatch.setattr("src.lastfm_corpus.fetch_track_tags", lambda title, artist, api_key: {})
    monkeypatch.setattr("src.lastfm_corpus.fetch_track_bio", lambda title, artist, api_key: "")

    corpus = build_corpus(["rock"], api_key="fake-key", delay_seconds=0)

    assert corpus == []
