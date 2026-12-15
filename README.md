# SoccerMap

[![tests](https://github.com/ivan-chongmx/SoccerMap/actions/workflows/tests.yml/badge.svg)](https://github.com/ivan-chongmx/SoccerMap/actions/workflows/tests.yml)

I built SoccerMap to show live football analytics on top of real match footage. The panels, the pitch map and the rings under the players follow the video frame by frame, and you can click any player for their stats.

Behind it is a Python pipeline over ten matches from the open [SoccerTrack v2](https://huggingface.co/datasets/atomscott/soccertrack-v2) dataset, and a model that predicts whether an action leads to a shot within 10 seconds (AUC 0.885 on two matches it never saw).

**[Try the live demo](https://ivan-chongmx.github.io/SoccerMap/)**: one goal, about 30 MB, best on a computer. Click a player to open their card.

**Built with:** Python, pandas, LightGBM, scikit-learn, OpenCV, and plain JavaScript for the player.

https://github.com/user-attachments/assets/da5da104-ca50-467b-b944-720fee6232cc

A 75-second demo: three player cards opened in the first 10 seconds, then the build-up to a goal. If the video does not load, [open the file](docs/demo.mp4).

## What it shows

- **Possession, pitch control, team shape and momentum**, live and in sync with the footage.
- **A player card.** Click a player to see their distance, passes, presses and more, counted from kickoff up to the current frame, with a heatmap and a pass map.
- **Expected threat (xT).** A trained model estimates the chance of a shot within 10 seconds of each ball action. An action's xT is how much it changes that chance.

Nothing on screen uses information from later in the match. A pass, for example, counts as completed only once a teammate has played the ball.

This is an analytics project. Player positions come from the dataset's labels; there is no computer vision.

## The shot model

LightGBM, trained on 11,874 ball actions from six matches, tuned on two more and tested once on the last two. Matches are never split between sets, because neighbouring actions are nearly identical.

| Test matches (4,143 actions) | AUC | Log loss | Brier |
| --- | --- | --- | --- |
| Full model: ball and player positions | 0.885 | 0.149 | 0.0417 |
| Ball features only | 0.881 | 0.150 | 0.0415 |
| Always guess the training average | 0.500 | 0.200 | 0.0479 |

- **The model works, but player positions add no measurable gain.** The difference in log loss between the first two rows is -0.0010, with a 95 % range of -0.0050 to +0.0028. Distance to goal carries most of the signal, and defences move with the ball, so the two overlap.
- **There are no class weights.** Only about 5 % of actions lead to a shot. Weighting them up would inflate every probability, and xT subtracts probabilities.
- **The probabilities run a little low on the test matches,** mostly on one of the two (3.5 % predicted, 5.6 % real).

<img src="docs/calibration.png" width="480" alt="Calibration plot: predicted against real shot share on the test matches. Both models sit slightly above the diagonal.">

## Average formation and pass network

![Pass networks for both teams in each half](docs/pass_network.png)

Each half has its own pitch because team B changed ten players at half-time. Numbers are the last three digits of the dataset's `player_id`.

## How it works

Each stage reads the previous stage's tables and writes its own.

| Stage | Module | Output |
| --- | --- | --- |
| 1. Download | `src.download` | raw files from Hugging Face |
| 2. Ingest | `src.ingest` | positions, ball and events as Parquet |
| 3. Smooth | `src.smooth` | positions with speeds |
| 4. Frame stats | `src.frame_stats` | possession, pitch control and team shape, 25 times a second |
| 5. Features | `src.features` | one row per ball action, all ten matches |
| 6. Shot model | `src.train_shot_model` | the models and their scores |
| 7. Threat | `src.threat` | xT per action, momentum per frame |
| 8. Player stats | `src.player_stats` | each player's running totals |
| 9. Charts | `src.charts` | the pass network |
| 10. Web export | `src.export_web` | clips and data for the player |

Most stages have a matching script in `scripts/` that recounts the results a second way, for example `python -m scripts.check_threat`. Those need the dataset. `python -m pytest` does not: it checks the main calculations on small made-up examples, and GitHub runs it on every push.

## Run it

You need Python 3.14, ffmpeg and about 65 GB of disk space. The dataset is gated: accept its terms on Hugging Face, then log in once with `hf auth login`.

```
python -m venv .venv
.venv\Scripts\activate            # Windows; elsewhere: source .venv/bin/activate
pip install -r requirements.txt

python -m src.download --split all
```

Run ingest once for each of the ten match ids in `config.yaml`:

```
python -m src.ingest --match 128057
```

Then, for the demo match:

```
python -m src.smooth --match 128057
python -m src.frame_stats --match 128057
python -m src.features
python -m src.train_shot_model
python -m src.train_shot_model --test
python -m src.threat --match 128057
python -m src.player_stats --match 128057
python -m src.charts --match 128057
python -m src.export_web --match 128057 --goal 3
```

Open `web/index.html` in Chrome. The player has not been tested in other browsers. Each goal's clip takes about 3.5 minutes to build; leave out `--goal 3` to build all five.

## Limitations

**Data**
- The ball position is interpolated between labelled events, so ball speed is not used anywhere.
- Player positions are rounded to a grid of about 1 m. They are smoothed over 1 second, a reasoned choice that was not checked against ground truth.
- In one test match (132831) the tracking of all players sways together for about 65 separate seconds, affecting 26 of its 2,437 events. It stays in the test set.
- Matches 132831 and 132877 have no possession or dead-ball codes.
- Seven shots are logged in the shooter's own half. These are treated as labelling errors and do not count as shots for the model.

**Estimates**
- Possession agrees with the data provider's own codes 90.4 % of the time in the demo match: 87.0 % in the first half, 93.7 % in the second.
- Pass accuracy, pass receivers, shots on target and presses are worked out from the events and positions, because the dataset does not label them. Team A's shots on target is probably one too low.
- xT is based on the chance of a shot, not of a goal, and the action just before a shot gets the whole jump.
- Momentum adds up each team's xT gains over 3 minutes. It mostly follows shots.
- Pitch control gives each spot to the nearest player and ignores speed. Line height assumes a back four.
- Player totals are not adjusted for minutes played.

**Display**
- The rings under the players are approximate, and looser on the left side of the pitch. Only the second half of the demo match is calibrated.

## Credit

Footage, tracking and event data: Atom Scott, Ikuma Uchida, Kento Kuroda, Yufi Kim and Keisuke Fujii, *SoccerTrack v2: A Full-Pitch Panoramic Video Dataset for Game State Reconstruction and Ball Action Spotting*, [arXiv:2508.01802](https://arxiv.org/abs/2508.01802), licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The footage here is cropped, its edges are faded, and graphics are drawn over it. Players appear only by the dataset's `player_id`.

Font: Barlow Condensed, under the SIL Open Font License.
