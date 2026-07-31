import json

from src.recommender import Song, UserProfile, Recommender, load_corpus, score_by_tags


def make_small_recommender() -> Recommender:
    songs = [
        Song(
            title="Sunny Pop Anthem",
            artist="Test Pop Artist",
            tags={"pop": 1.0, "happy": 0.8, "dance": 0.3},
            seed_tags=["pop"],
        ),
        Song(
            title="Late Night Lofi",
            artist="Test Lofi Artist",
            tags={"lofi": 1.0, "chill": 0.9, "sad": 0.2},
            seed_tags=["lofi"],
        ),
    ]
    return Recommender(songs)


def test_recommend_ranks_tag_matches_higher():
    user = UserProfile(favorite_genre="pop", favorite_mood="happy")
    rec = make_small_recommender()
    results = rec.recommend(user, k=2)

    # Late Night Lofi has zero tag overlap with "pop"/"happy" (score 0.0), so
    # MIN_SCORE excludes it rather than padding the results out to k.
    assert len(results) == 1
    assert results[0].title == "Sunny Pop Anthem"


def test_recommend_partial_tag_match_still_ranks_above_no_match():
    # "hard rock" should still count as a match for favorite_genre="rock",
    # just weighted lower than an exact tag match would be.
    songs = [
        Song(title="Hard Rock Banger", artist="Rock Artist", tags={"hard rock": 1.0, "guitar": 0.4}),
        Song(title="Ambient Drift", artist="Ambient Artist", tags={"ambient": 1.0, "chill": 0.5}),
    ]
    rec = Recommender(songs)
    user = UserProfile(favorite_genre="rock")

    results = rec.recommend(user, k=2)

    assert results[0].title == "Hard Rock Banger"


def test_recommend_favorite_artist_bonus_outranks_weak_tag_match():
    songs = [
        Song(title="No Tag Overlap", artist="Beloved Artist", tags={"obscure": 0.3}),
        Song(title="Weak Genre Match", artist="Other Artist", tags={"pop": 0.2}),
    ]
    rec = Recommender(songs)
    user = UserProfile(favorite_genre="pop", favorite_artists=["Beloved Artist"])

    results = rec.recommend(user, k=2)

    assert results[0].title == "No Tag Overlap"


def test_disliked_tag_and_artist_lower_the_score():
    song = Song(title="Sad Song", artist="Disliked Artist", tags={"sad": 0.8, "pop": 0.5})

    neutral_score, _ = score_by_tags(UserProfile(favorite_genre="pop"), song)
    disliked_tag_score, _ = score_by_tags(UserProfile(favorite_genre="pop", disliked_tags=["sad"]), song)
    disliked_artist_score, _ = score_by_tags(
        UserProfile(favorite_genre="pop", disliked_tags=["Disliked Artist"]), song
    )

    assert disliked_tag_score < neutral_score
    assert disliked_artist_score < neutral_score


def test_recommend_handles_empty_profile_gracefully():
    rec = make_small_recommender()
    user = UserProfile()

    results = rec.recommend(user, k=2)

    # An empty profile gives every song a score of exactly 0.0 (no signal at
    # all), which MIN_SCORE excludes - "gracefully" means returning no
    # recommendations rather than padding out to k with meaningless picks.
    assert len(results) == 0
    for song in rec.songs:
        score, reasons = score_by_tags(user, song)
        assert score == 0.0
        assert reasons == []


def test_explain_recommendation_returns_non_empty_string():
    user = UserProfile(favorite_genre="pop", favorite_mood="happy")
    rec = make_small_recommender()
    song = rec.songs[0]

    explanation = rec.explain_recommendation(user, song)

    assert isinstance(explanation, str)
    assert explanation.strip() != ""
    assert "no strong matches" not in explanation


def test_load_corpus_parses_json_into_songs(tmp_path):
    corpus_data = [
        {"title": "A", "artist": "Artist A", "tags": {"pop": 1.0}, "seed_tags": ["pop"], "bio": "bio a"},
        {"title": "B", "artist": "Artist B", "tags": {"lofi": 1.0}, "seed_tags": ["lofi"], "bio": ""},
    ]
    path = tmp_path / "corpus.json"
    path.write_text(json.dumps(corpus_data), encoding="utf-8")

    songs = load_corpus(str(path))

    assert len(songs) == 2
    assert isinstance(songs[0], Song)
    assert songs[0].title == "A"
    assert songs[0].tags == {"pop": 1.0}
    assert songs[1].bio == ""
