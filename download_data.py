"""Download the Spotify songs dataset used by this project.

Source: the TidyTuesday 2020-01-21 Spotify songs dataset, hosted on
GitHub by the R for Data Science community. It contains Spotify audio
features (danceability, energy, valence, tempo, acousticness, and
more) for tracks collected from Spotify playlists.

    https://raw.githubusercontent.com/rfordatascience/tidytuesday/master/data/2020/2020-01-21/spotify_songs.csv

Run:  python3 download_data.py
"""

import os
import urllib.request

URL = (
    "https://raw.githubusercontent.com/rfordatascience/tidytuesday/"
    "master/data/2020/2020-01-21/spotify_songs.csv"
)
DEST = os.path.join(os.path.dirname(__file__), "data", "spotify_songs.csv")


def main() -> None:
    os.makedirs(os.path.dirname(DEST), exist_ok=True)
    print(f"Downloading {URL}")
    urllib.request.urlretrieve(URL, DEST)
    size_mb = os.path.getsize(DEST) / 1e6
    print(f"Saved {DEST} ({size_mb:.1f} MB)")


if __name__ == "__main__":
    main()
