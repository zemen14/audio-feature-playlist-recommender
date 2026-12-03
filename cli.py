"""Command line interface for the Audio Feature Playlist Recommender.

Examples:
    python3 cli.py recommend --track "Shape of You" --top 5
    python3 cli.py recommend --track "Blinding Lights" --artist "The Weeknd"
    python3 cli.py playlist --mood workout --size 10
    python3 cli.py stats
"""

from __future__ import annotations

import argparse
import os
import sys

from recommender import FEATURES, MOODS, Recommender, build_playlist, load_and_clean

DEFAULT_DATA = os.path.join(os.path.dirname(__file__), "data", "spotify_songs.csv")


def fmt_seed(seed) -> str:
    feats = "  ".join(f"{f}={seed[f]:.2f}" for f in ["danceability", "energy", "valence", "tempo"])
    return f'Seed: "{seed["track_name"]}" by {seed["track_artist"]}\n  {feats}'


def cmd_recommend(args) -> int:
    df = load_and_clean(args.data)
    rec = Recommender(df)
    try:
        seed, results = rec.recommend(args.track, args.artist, args.top)
    except ValueError as exc:
        print(f"Error: {exc}")
        return 1
    print(fmt_seed(seed))
    print(f"Top {len(results)} most similar tracks (cosine similarity, standardized features):")
    for i, (_, r) in enumerate(results.iterrows(), 1):
        print(f'  {i}. "{r["track_name"]}" by {r["track_artist"]}  (similarity {r["similarity"]:.3f})')
        print(f'     {r["why"]}')
    return 0


def cmd_playlist(args) -> int:
    df = load_and_clean(args.data)
    try:
        picked = build_playlist(df, args.mood, args.size)
    except ValueError as exc:
        print(f"Error: {exc}")
        return 1
    print(f'Playlist mood: {args.mood} -- {MOODS[args.mood]["description"]}')
    print(f"{len(picked)} tracks from {len(df)} cleaned tracks:")
    for i, (_, r) in enumerate(picked.iterrows(), 1):
        print(
            f'  {i}. "{r["track_name"]}" by {r["track_artist"]}'
            f'  (energy {r["energy"]:.2f}, valence {r["valence"]:.2f}, tempo {r["tempo"]:.0f} BPM)'
        )
    return 0


def cmd_stats(args) -> int:
    df = load_and_clean(args.data)
    print(f"Cleaned dataset: {len(df)} tracks, {df['track_artist'].nunique()} unique artists")
    print("Feature means (after cleaning):")
    for f in FEATURES:
        print(f"  {f:<18} mean {df[f].mean():.3f}   min {df[f].min():.3f}   max {df[f].max():.3f}")
    if "playlist_genre" in df.columns:
        print("Tracks per playlist genre:")
        for genre, count in df["playlist_genre"].value_counts().items():
            print(f"  {genre:<10} {count}")
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default=DEFAULT_DATA, help="Path to the dataset CSV")
    sub = parser.add_subparsers(dest="command", required=True)

    p_rec = sub.add_parser("recommend", help="Find tracks similar to a seed track")
    p_rec.add_argument("--track", required=True, help="Seed track title (or part of it)")
    p_rec.add_argument("--artist", default=None, help="Optional artist filter")
    p_rec.add_argument("--top", type=int, default=5, help="How many recommendations")
    p_rec.set_defaults(func=cmd_recommend)

    p_pl = sub.add_parser("playlist", help="Build a mood playlist")
    p_pl.add_argument("--mood", required=True, choices=sorted(MOODS))
    p_pl.add_argument("--size", type=int, default=10, help="Playlist length")
    p_pl.set_defaults(func=cmd_playlist)

    p_stats = sub.add_parser("stats", help="Print dataset summary statistics")
    p_stats.set_defaults(func=cmd_stats)

    args = parser.parse_args(argv)
    if not os.path.exists(args.data):
        print(f"Dataset not found at {args.data}. Run: python3 download_data.py")
        return 1
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
