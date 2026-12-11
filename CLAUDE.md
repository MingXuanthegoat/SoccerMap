# SoccerMap

Weekend portfolio MVP (Sat 12 – Sun 13 Dec 2026): live football analytics on SoccerTrack v2.
Footage plays on the left; a top-down pitch with live panels plays on the right, in sync.
Analytics only. No computer vision this weekend: player positions come from SoccerTrack's labels.

## Goals
- Load one full match (both halves) into Parquet tables: positions, ball, events.
- Four live panels synced to the footage: possession, pitch control, team shape, momentum.
- A clickable player stats card, counted from kickoff up to the current frame.
- One trained model: shot-likelihood classifier, driving expected threat (xT) and momentum.
- Post-match charts (heatmaps, average formation, pass network, distance) and highlight clips.
- Demo MP4 (60–90 s) and a small web player. README with model results and limitations.

## Non-goals (do not build unless asked)
- Detection, tracking, homography or any vision pipeline (future work).
- Broadcast or professional footage.
- Win probability.
- Ball speed or ball trajectory stats (the ball track is interpolated).
- Jersey numbers or player names. Use `player_id`.
- Accounts, databases, cloud deployment.

## Data: SoccerTrack v2, release v1.2 (Hugging Face `atomscott/soccertrack-v2`, gated)
Downloaded into `data/raw/` (gitignored). Licence CC BY 4.0: credit the dataset and cite arXiv 2508.01802.

| Folder | Content | Notes |
| --- | --- | --- |
| `videos/<match>/<match>_panorama_{1st,2nd}_half.mp4` | 4K panorama per half | ~3.3–6.7 GB each |
| `gsr/<match>/<match>_{1st,2nd}.json` | Per-frame pitch positions, player_id, track_id, role, team side, jersey | ~2.7 GB each. Stream-parse with ijson; never json.load |
| `bas/<match>/<match>_12_class_events.json` | Ball action events, 12 classes, team, player_id, `frame` | ~400 KB per match |
| `ball/<match>_{1st,2nd}_ball.npz` | Ball position per frame | Interpolated between event anchors |

Facts that matter:
- 25 fps everywhere. Label frame k == video frame k (1-based). Use the event `frame` field; do not recompute it from `position`.
- In 14 of 20 halves the MP4 stream starts at 1.000 s. Decode by frame index. If cutting with `ffmpeg -ss`, add 1.000 s in those halves.
- Positions (players and ball) are rounded to a 1.05 m × 0.68 m grid. Always smooth before computing velocity or speed.
- Game-state files hold only the 22 players/goalkeepers: no referees, no ball.
- Ball track: one row per frame, NaN with `status = -1` where missing. It moves in straight lines between labelled events. Do not compute ball speed from it.
- Pitch: 105 × 68 m, origin at the centre circle. x towards the right half as seen from the camera, y towards the near touchline. x in [-52.5, 52.5], y in [-34, 34].
- Matches and split: train 117092, 118575, 118576, 118577, 118578, 128058; validation 117093 (M2), 132877 (M10); test 128057 (M7), 132831 (M9).
- Demo match: **128057 (M7)**, a test match, so the model shown never saw it.
- Exact JSON field names: confirm with `scripts/peek_gsr.py` before writing `ingest.py`, and record them here.

## Pipeline (each stage reads the previous stage's file and writes its own)
1. `src/download.py` – fetch from Hugging Face (revision `v1.2`).
2. `src/ingest.py` – JSON/npz → `outputs/<match>/positions.parquet`, `ball.parquet`, `events.parquet`.
3. `src/smooth.py` – Savitzky–Golay on x, y per player; add vx, vy, speed; drop speeds > 10 m/s.
4. `src/possession.py`, `src/shape.py`, `src/pitch_control.py` → `frame_stats.parquet` (25 fps; export at 5 Hz for display).
5. `src/features.py` → one row per ball event, all matches → `outputs/features.parquet`.
6. `src/train_shot_model.py` → `outputs/model/` with metrics and calibration plot.
7. `src/threat.py` → xT per event and momentum per frame for the demo match.
8. `src/player_stats.py` → cumulative per-player stats per frame → `player_stats.parquet`.
9. `src/events.py`, `src/charts.py` → highlight clips and post-match PNGs.
10. `src/render.py` → demo MP4. `src/export_web.py` → 5 Hz JSON for `web/`.

### Table contracts
- positions: match_id, half, frame, t_sec, player_id, team_side, role, x_m, y_m, vx, vy, speed
- ball: match_id, half, frame, x_m, y_m, status
- events: match_id, half, frame, label, team_side, player_id
- frame_stats: match_id, half, frame, possession, width, length, compactness, line_height, control_left, control_right, momentum
- player_stats: match_id, half, frame, player_id, distance, hs_distance, sprints, top_speed, passes, passes_completed_est, crosses, high_passes, carries, headers, shots, tackles, blocks, presses, xt_added, time_def/mid/att_third

The positions table is the contract between data and analytics. A future vision pipeline must produce the same table.

## Analytics definitions (thresholds live in config.yaml)
- Possession: team of the last labelled ball action; switches on the other team's action; out of play pauses the clock; nearest player to the ball breaks ties.
- Pitch control: Voronoi of the 22 players per frame (stretch: speed-aware model).
- Team shape (exclude goalkeepers): width, length, convex hull area, defensive line height.
- Momentum: rolling 3-minute sum of xT added per team.
- High speed > 5.5 m/s; sprint > 7 m/s for ≥ 1 s; press = within 3 m of the ball carrier while closing in.
- Pass completed (estimate): next ball action is by a teammate.

## Shot-likelihood model
- Rows: one per ball event. Label: acting team records a shot (or goal) within 10 s.
- Features: ball position, distance and angle to goal, action type, time since possession change; tracking features (defenders between ball and goal, nearest defender distance, defensive compactness and line height, attackers ahead of the ball).
- LightGBM with class weights. Split by match only (never by row). Tune on M2 + M10, report on M7 + M9.
- Baseline: same model with ball features only. Report AUC, log loss, Brier and a calibration plot.
- xT of an action = shot likelihood after − before.

## Conventions
- Python 3.11, pandas + pyarrow, numpy, scipy, ijson, lightgbm, scikit-learn, matplotlib, opencv-python, huggingface_hub. Pin versions in requirements.txt.
- All paths, match ids and thresholds in `config.yaml`. Every stage runnable as one command: `python -m src.<stage> --match 128057`.
- Generated files go in `outputs/` (gitignored). Raw data in `data/raw/` (gitignored). Never commit video or JSON data.
- Small, typed functions; docstrings state units (metres, seconds, frames).
- Use player_id only. No player names or individual profiles.

## How to work in this repo
- One milestone per request. Run the output and show a quick check (a plot, row counts, a sample frame) before moving on.
- Do not start work listed under Non-goals.
- Explain non-obvious fixes in the commit message; the author will be asked about them in interviews.

## Weekend checkpoints
- Saturday night: a rendered video with the four live panels exists. Cut line if not: ball-only model, finish render Sunday morning.
- Sunday midday: the player card works. Cut line if not: featured player in the MP4 only, drop the web player, ship 2 highlight types.
