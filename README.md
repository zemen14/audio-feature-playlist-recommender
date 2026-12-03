# Audio Feature Playlist Recommender

A content-based music recommender built on Spotify audio features. Give it a
seed track and it returns the most similar tracks in a 26,229-track dataset,
with a plain-language explanation of *which* audio features matched. It also
builds mood playlists (workout, calm focus, happy, party) from transparent
feature rules.

Built by Zemen Bariagabr, Computer Engineering, UC Santa Cruz.

## What it does

- **Track similarity recommender.** Pick any track in the dataset and get the
  top-N most similar tracks by audio profile: danceability, energy,
  speechiness, acousticness, instrumentalness, liveness, valence, tempo, and
  loudness. Every recommendation includes the three features that matched
  most closely, so the result is explainable rather than a black box.
- **Mood playlist builder.** Four moods defined as explicit feature rules
  (for example, *workout* = energy >= 0.75, tempo >= 118 BPM,
  danceability >= 0.60), ranked by a simple additive score. The rule used is
  printed at the top of every playlist, so a reviewer can see exactly why
  each track was picked.
- **Dataset summary.** Means and ranges for every feature and track counts
  per playlist genre.

## Dataset

Real data, not synthetic. The
[TidyTuesday 2020-01-21 Spotify songs dataset](https://raw.githubusercontent.com/rfordatascience/tidytuesday/master/data/2020/2020-01-21/spotify_songs.csv),
hosted on GitHub by the R for Data Science community: Spotify audio features
for tracks collected from Spotify playlists (pop, rap, EDM, R&B, latin, rock).

- Raw file: 32,833 rows
- After cleaning: **26,229 tracks, 10,692 unique artists**
- Cleaning: drop rows missing a name, artist, or any audio feature; drop
  duplicate `track_id`s (the source lists a track once per playlist it
  appears in); drop duplicate name + artist pairs.

Download it with:

```bash
python3 download_data.py
```

## How similarity is computed

1. Each track becomes a 9-dimensional vector of audio features.
2. Features live on different scales (valence is 0 to 1, tempo is BPM,
   loudness is dB), so every feature is z-score standardized using the
   dataset mean and standard deviation.
3. Similarity between two tracks is the **cosine similarity** of their
   standardized vectors, implemented directly with numpy. No scikit-learn
   dependency.
4. The explanation for a match lists the three features with the smallest
   absolute difference in standardized space.

## Quick start

```bash
pip install -r requirements.txt   # pandas and numpy only
python3 download_data.py          # fetch the dataset into data/
python3 cli.py recommend --track "Shape of You" --artist "Ed Sheeran" --top 5
python3 cli.py playlist --mood workout --size 10
python3 cli.py stats
python3 tests/test_recommender.py # smoke tests
```

## Example output (real runs)

```text
$ python3 cli.py recommend --track "Shape of You" --artist "Ed Sheeran" --top 5
Seed: "Shape of You" by Ed Sheeran
  danceability=0.82  energy=0.65  valence=0.93  tempo=95.98
Top 5 most similar tracks (cosine similarity, standardized features):
  1. "Brujeria" by El Gran Combo De Puerto Rico  (similarity 0.964)
     close on instrumentalness 0.00, acousticness 0.56, tempo 93.03
  2. "Quizas - Remix" by Tony Dize  (similarity 0.960)
     close on instrumentalness 0.00, speechiness 0.07, energy 0.68
  3. "On The Low" by Burna Boy  (similarity 0.958)
     close on valence 0.94, instrumentalness 0.01, liveness 0.08
  4. "Me Quedaré Contigo" by El Micha  (similarity 0.955)
     close on instrumentalness 0.00, loudness -3.29, liveness 0.08
  5. "Ordinary" by Wayne Brady  (similarity 0.954)
     close on instrumentalness 0.00, acousticness 0.59, liveness 0.08
```

Shape of You is a mid-tempo, high-valence, danceable vocal track, and the
recommender finds exactly that profile in latin and afrobeats tracks, which
is the expected behavior for a feature-only model: it matches *sound*, not
artist or genre labels.

```text
$ python3 cli.py recommend --track "Blinding Lights" --artist "The Weeknd" --top 5
Seed: "Blinding Lights" by The Weeknd
  danceability=0.51  energy=0.80  valence=0.34  tempo=171.02
  1. "Part-Time Lover" by Dabin  (similarity 0.992)
  2. "POP/STARS" by K/DA  (similarity 0.987)  -- tempo 170.04 vs the seed's 171.02
  3. "Criminal" by Framing Hanley  (similarity 0.985)
  4. "On Our Own" by Showtek  (similarity 0.981)
  5. "Painkiller" by DREAMERS  (similarity 0.979)
```

```text
$ python3 cli.py playlist --mood workout --size 10
Playlist mood: workout -- High energy workout: energy >= 0.75, tempo >= 118 BPM, danceability >= 0.60
10 tracks from 26229 cleaned tracks:
  1. "SuperThug" by N.O.R.E.  (energy 0.95, valence 0.38, tempo 192 BPM)
  2. "Freestyler" by Bomfunk MC's  (energy 0.96, valence 0.92, tempo 164 BPM)
  3. "Personality" by Mr. WildFire  (energy 0.98, valence 0.51, tempo 150 BPM)
  ...
```

```text
$ python3 cli.py playlist --mood calm-focus --size 10
Playlist mood: calm-focus -- Calm focus: energy <= 0.45, acousticness >= 0.40, speechiness <= 0.10 (few lyrics)
  1. "Reach" by chief.  (energy 0.07, valence 0.26, tempo 73 BPM)
  2. "Life" by Slumberville  (energy 0.12, valence 0.13, tempo 74 BPM)
  3. "Revell" by Smoke Trees  (energy 0.09, valence 0.53, tempo 81 BPM)
  ...
```

Full outputs are saved in `examples/`.

## Project layout

```text
recommender.py     core library: cleaning, similarity, mood playlists
cli.py             command line interface (recommend / playlist / stats)
download_data.py   fetches the dataset from its public source
tests/             smoke tests on a tiny in-memory dataset
examples/          real CLI output from the runs above
data/              dataset lands here (gitignored, download it)
```

## Limitations, honestly

- **Audio features only.** The model knows nothing about lyrics, artist,
  cultural context, or listening history, so it can recommend a salsa track
  for a pop seed when their feature profiles genuinely match. A production
  system would blend this with collaborative filtering from user behavior.
- **Dataset bias.** The tracks come from Spotify playlists in six genres
  collected around 2020, so newer music and other genres are underrepresented.
- **Popularity is ignored.** Obscure and famous tracks compete purely on
  sound, which is a feature for discovery and a bug for mainstream taste.
- **Mood rules are hand-set thresholds,** not learned from labeled data.
  They are transparent and easy to tune, but a learned model would likely
  track human mood labels better.
- **Explanations name the closest features,** which explains the geometry,
  not why a listener will enjoy the track.

## Possible extensions

- Blend in collaborative filtering or playlist co-occurrence.
- Add a small web UI that plays 30-second previews next to each match.
- Learn mood classifiers from labeled playlists instead of fixed thresholds.
- Weight features per user (some listeners care about tempo, others valence).
