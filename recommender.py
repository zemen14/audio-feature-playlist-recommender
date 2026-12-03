"""Audio Feature Playlist Recommender.

Loads a Spotify-style track dataset, standardizes the audio features
(danceability, energy, valence, tempo, and friends), and provides:

* a content-based track similarity recommender (cosine similarity over
  standardized audio features), with a plain-language explanation of
  which features matched for every recommendation, and
* a mood / energy playlist builder based on transparent feature rules.

Only pandas and numpy are required. Similarity is implemented directly
with numpy so there is no scikit-learn dependency.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# Audio features used for similarity. These are the continuous features
# Spotify publishes per track. ``key`` and ``mode`` are musical metadata
# (pitch class / major-minor), not magnitudes, so they are left out of
# the distance computation.
FEATURES = [
    "danceability",
    "energy",
    "speechiness",
    "acousticness",
    "instrumentalness",
    "liveness",
    "valence",
    "tempo",
    "loudness",
]

# Features already on a 0..1 scale. tempo (BPM) and loudness (dB) are
# not, which is exactly why every feature is z-score standardized
# before similarity is computed.
UNIT_FEATURES = [
    "danceability",
    "energy",
    "speechiness",
    "acousticness",
    "instrumentalness",
    "liveness",
    "valence",
]


def load_and_clean(path: str) -> pd.DataFrame:
    """Load the raw CSV and return a cleaned, de-duplicated DataFrame.

    Cleaning steps:
    * keep only the columns the recommender needs,
    * drop rows missing a track name, artist, or any audio feature,
    * drop duplicate track_ids (the source dataset lists the same track
      once per playlist it appears in),
    * drop the occasional exact duplicate track name + artist pair.
    """
    df = pd.read_csv(path)
    keep = ["track_id", "track_name", "track_artist", "playlist_genre"] + FEATURES
    df = df[[c for c in keep if c in df.columns]].copy()
    df = df.dropna(subset=["track_name", "track_artist"] + FEATURES)
    if "track_id" in df.columns:
        df = df.drop_duplicates(subset=["track_id"])
    df = df.drop_duplicates(subset=["track_name", "track_artist"])
    return df.reset_index(drop=True)


class Recommender:
    """Cosine-similarity recommender over standardized audio features."""

    def __init__(self, df: pd.DataFrame):
        self.df = df.reset_index(drop=True)
        raw = self.df[FEATURES].to_numpy(dtype=float)
        self.means = raw.mean(axis=0)
        self.stds = raw.std(axis=0)
        self.stds[self.stds == 0] = 1.0  # avoid divide-by-zero on a constant column
        self.z = (raw - self.means) / self.stds
        norms = np.linalg.norm(self.z, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        self.unit = self.z / norms

    def find_track(self, query: str, artist: str | None = None) -> int:
        """Return the row index of the best match for a track title query."""
        names = self.df["track_name"].str.lower()
        mask = names.str.contains(query.lower(), regex=False)
        if artist:
            mask &= self.df["track_artist"].str.lower().str.contains(
                artist.lower(), regex=False
            )
        hits = self.df[mask]
        if hits.empty:
            raise ValueError(f"No track matching {query!r} found in the dataset.")
        # Prefer an exact title match, then the first hit.
        exact = hits[names[hits.index] == query.lower()]
        return (exact if not exact.empty else hits).index[0]

    def _explain(self, seed_idx: int, other_idx: int, top: int = 3) -> str:
        """Name the features whose standardized values are closest."""
        diffs = np.abs(self.z[seed_idx] - self.z[other_idx])
        order = np.argsort(diffs)[:top]
        parts = []
        for j in order:
            parts.append(f"{FEATURES[j]} {self.df.iloc[other_idx][FEATURES[j]]:.2f}")
        return "close on " + ", ".join(parts)

    def recommend(
        self, query: str, artist: str | None = None, top_n: int = 5
    ) -> tuple[pd.Series, pd.DataFrame]:
        """Return (seed track, DataFrame of the top_n most similar tracks)."""
        seed_idx = self.find_track(query, artist)
        sims = self.unit @ self.unit[seed_idx]
        order = np.argsort(-sims)
        rows = []
        for idx in order:
            if idx == seed_idx:
                continue
            row = self.df.iloc[idx]
            rows.append(
                {
                    "track_name": row["track_name"],
                    "track_artist": row["track_artist"],
                    "similarity": float(sims[idx]),
                    "why": self._explain(seed_idx, idx),
                }
            )
            if len(rows) >= top_n:
                break
        return self.df.iloc[seed_idx], pd.DataFrame(rows)


# Mood rules are deliberately transparent: a filter on raw features plus
# a simple additive score, both printed in the playlist output header.
MOODS = {
    "workout": {
        "description": "High energy workout: energy >= 0.75, tempo >= 118 BPM, danceability >= 0.60",
        "filter": lambda d: (d["energy"] >= 0.75)
        & (d["tempo"] >= 118)
        & (d["danceability"] >= 0.60),
        "score": lambda d: d["energy"] + d["danceability"] + d["tempo"] / 200.0,
    },
    "calm-focus": {
        "description": "Calm focus: energy <= 0.45, acousticness >= 0.40, speechiness <= 0.10 (few lyrics)",
        "filter": lambda d: (d["energy"] <= 0.45)
        & (d["acousticness"] >= 0.40)
        & (d["speechiness"] <= 0.10),
        "score": lambda d: d["acousticness"] + d["instrumentalness"] - d["energy"],
    },
    "happy": {
        "description": "Happy / feel-good: valence >= 0.70 and energy >= 0.50",
        "filter": lambda d: (d["valence"] >= 0.70) & (d["energy"] >= 0.50),
        "score": lambda d: d["valence"] + d["energy"],
    },
    "party": {
        "description": "Party: danceability >= 0.75, energy >= 0.70, valence >= 0.50",
        "filter": lambda d: (d["danceability"] >= 0.75)
        & (d["energy"] >= 0.70)
        & (d["valence"] >= 0.50),
        "score": lambda d: d["danceability"] + d["energy"] + d["valence"],
    },
}


def build_playlist(df: pd.DataFrame, mood: str, size: int = 10) -> pd.DataFrame:
    """Return the top `size` tracks for a mood, best score first."""
    if mood not in MOODS:
        raise ValueError(f"Unknown mood {mood!r}. Choose from: {', '.join(MOODS)}")
    rule = MOODS[mood]
    picked = df[rule["filter"](df)].copy()
    picked["score"] = rule["score"](picked)
    picked = picked.sort_values("score", ascending=False)
    # Avoid listing the same song twice under variant titles, e.g.
    # "Song (feat. X)" and "Song" by the same artist.
    core = picked["track_name"].str.split("(").str[0].str.split(" - ").str[0].str.strip().str.lower()
    picked = picked[~(core + "|" + picked["track_artist"].str.lower()).duplicated()]
    picked = picked.head(size)
    return picked[["track_name", "track_artist", "energy", "valence", "tempo", "score"]]
