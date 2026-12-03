"""Smoke tests for the recommender, runnable with plain python3:

    python3 tests/test_recommender.py

Builds a tiny in-memory dataset where the expected nearest neighbor of
the seed track is obvious, and checks the recommender finds it.
"""

import os
import sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from recommender import FEATURES, Recommender, build_playlist  # noqa: E402


def make_df() -> pd.DataFrame:
    base = {
        "danceability": 0.80, "energy": 0.90, "speechiness": 0.05,
        "acousticness": 0.05, "instrumentalness": 0.0, "liveness": 0.10,
        "valence": 0.85, "tempo": 128.0, "loudness": -4.0,
    }
    near = dict(base, energy=0.88, tempo=126.0, valence=0.83)
    far = {
        "danceability": 0.25, "energy": 0.15, "speechiness": 0.04,
        "acousticness": 0.92, "instrumentalness": 0.80, "liveness": 0.08,
        "valence": 0.20, "tempo": 70.0, "loudness": -18.0,
    }
    rows = []
    for name, feats in [("Seed Song", base), ("Near Song", near), ("Far Song", far)]:
        row = {"track_name": name, "track_artist": "Tester", "playlist_genre": "pop"}
        row.update(feats)
        rows.append(row)
    return pd.DataFrame(rows)[["track_name", "track_artist", "playlist_genre"] + FEATURES]


def main() -> None:
    df = make_df()
    rec = Recommender(df)
    seed, results = rec.recommend("Seed Song", top_n=2)
    assert seed["track_name"] == "Seed Song"
    assert results.iloc[0]["track_name"] == "Near Song", results
    assert results.iloc[0]["similarity"] > results.iloc[1]["similarity"]
    assert "close on" in results.iloc[0]["why"]

    workout = build_playlist(df, "workout", size=5)
    assert list(workout["track_name"]) == ["Seed Song", "Near Song"], workout
    print("All tests passed.")


if __name__ == "__main__":
    main()
