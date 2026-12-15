# SoccerMap

Live football analytics on SoccerTrack v2.
Footage fills the screen; a top-down pitch and live panels are laid over it, in sync, and can be moved and resized.
Analytics only. No computer vision: player positions come from SoccerTrack's labels.

## Goals
- Load one full match (both halves) into Parquet tables: positions, ball, events.
- Four live panels synced to the footage: possession, pitch control, team shape, momentum.
- A clickable player stats card, counted from kickoff up to the current frame.
- One trained model: shot-likelihood classifier, driving expected threat (xT) and momentum.
- A post-match chart (average formation and pass network). Heatmaps are in the player card; the goal menu serves as the highlight clips.
- A web player (the main product) and a demo MP4 (60–90 s) recorded from it. README with model results and limitations.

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
- Ball track: one row per frame. It moves in straight lines between labelled events. Do not compute ball speed from it. NaN with `status = -1` only where the provider has no value (in practice only M10's first 10 frames; M7 has none).
- Ball `status` codes (inferred from the events; undocumented): 0 = dead ball, 1 = team A in possession, 2 = team B in possession, 3 = loose/contested. Codes follow team identity, not side. The code often still shows the old team at an event's own frame, so ingest reads it 5 frames later (`ball.status_lag_frames`): agreement with PASS/DRIVE teams is then 98.2–99.6 % in every half that has codes.
- **M9 (132831) and M10 (132877) have no possession codes: `status` is 4 on almost every frame.** There team A = the right side in the 1st half, linked to the 2nd half by player_id. They have no dead-ball signal either, so do not use `status` as a model feature (it would be missing in one validation and one test match).
- M9's positions sway as a whole for about 65 separate seconds (≥ 3 players above 9 m/s at once, up to 16, with the average direction flipping each second; 26 of 2,437 events fall in them). Likely a camera-mapping fault in the source. Do not trust M9 speeds there.
- M9 and M10 positions stop exactly at the pitch lines (x ±52.5, y ±34), unlike the other matches.
- Pitch: 105 × 68 m, origin at the centre circle. x towards the right half as seen from the camera, y towards the near touchline. Nominal x in [-52.5, 52.5], y in [-34, 34], but values run past the lines: the ball reaches ±57.75 when dead; players reach x -66 to 60 and y ±41 (M7: 0.6 % of rows are > 1.5 m outside, mostly goalkeepers behind the goal line and players taking throw-ins/corners). These are real, so keep them in positions; clip to the pitch only where a stage needs it (pitch control, shape).
- **`team` in GSR and events is a pitch side ("left"/"right") and swaps at half-time.** Positions and events carry a stable `team` ("A"/"B") as well as `team_side`. Team A = the team ball status 1 refers to (in M7, player_ids 506459–506469: "right" in the 1st half, "left" in the 2nd).
- `player_id` is one person for the whole match (team A in M7 keeps the same ids and jerseys in both halves). Squads can change heavily at half-time: in M7, team B makes 10 substitutions at the break (including the goalkeeper), plus one in each half (#30→#52 at 35:23 of the 1st half, #52→#88 at 21:34 of the 2nd). The provider's `raw/<match>/<match>_player_nodes.csv` records these as `changeOut`/`changeIn` events with times, which is the source to use for minutes played. Do not map players across halves by jersey or position. Assign `team` per half from side.
- Event `team` matches the actor's GSR side for every label except OUT (14 of 70 disagree in M7; probably the team awarded the restart). Use GSR side + player_id for OUT, not the event `team`.

### Real field names (confirmed on the raw files, 11 Dec 2026)
**GSR JSON** (SoccerNet-GSR / COCO layout, not grouped by frame): top level `info`, `images[]` (one per frame), then `annotations[]` (starts ~25 MB in). Stream `ijson.items(f, "annotations.item")` and group by `image_id`.
- `info`: `id` (per-half id, e.g. "913"), `name` ("CLPD-128057-1st"), `frame_rate` (25), `seq_length` (number of frames).
- `image_id` = "3" + `info.id` + 6-digit frame, so `frame = int(image_id[-6:])`.
- Each frame has one pitch annotation (`supercategory: "pitch"`, `category_id: 5`, `lines` in normalised image coords: skip it) and the person annotations (`supercategory: "object"`).
- Person annotation: `id`, `image_id`, `track_id` (not player_id; skip), `category_id` (1 player, 2 goalkeeper), `attributes` {`role` ("player"/"goalkeeper"), `jersey` (str), `team` ("left"/"right"), `player_id` (int)}, `bbox_pitch` {`x_bottom_middle`, `y_bottom_middle`, plus identical `_left`/`_right`} in metres, `bbox_pitch_raw` (same keys, also on the grid), `bbox_image` {`x`, `y`, `w`, `h`, `x_center`, `y_center`} in pixels (frames are 4096 × 1080).
- Position = (`bbox_pitch.x_bottom_middle`, `bbox_pitch.y_bottom_middle`). Frames with exactly 22 people: 94.2–100 % per match (all of them in M7). The rest hold 14–21; 128058 has 287 frames with 23–25, where substitutes overlap with the players they replace. A few frames hold nobody (13 in M10, 5 in M9, 1 in 117092).

**Events JSON** `bas/<match>/<match>_12_class_events.json`: `{match_id, fps, clock, actions[]}`. Action: `gameTime` ("1 - 3:37", the half is before " - "), `label`, `position` (ms as a string), `frame` (int, 1-based), `team` ("left"/"right"), `player_id` (string; missing on a few BLOCK/PASS/HEADER events).
- Labels: PASS, DRIVE (= carry), HIGH PASS, OUT, THROW IN, CROSS, PLAYER SUCCESSFUL TACKLE, BALL PLAYER BLOCK, FREE KICK, SHOT, GOAL, HEADER.
- M7: 1,932 events, 22 SHOT + 5 GOAL. HEADER appears only once. There is one exact duplicate event (drop it in ingest).

**Ball npz** `ball/<match>_<half>_ball.npz`: `frame` (int32, 1..N), `x`, `y` (float32, metres), `status` (int8), `y_flipped` (scalar bool, False).

**Video**: OpenCV seeking with `CAP_PROP_POS_FRAMES` is frame-accurate (it matches sequential decoding at frame 1000 of M7 1st half), so render can seek directly.
- Matches and split: train 117092, 118575, 118576, 118577, 118578, 128058; validation 117093 (M2), 132877 (M10); test 128057 (M7), 132831 (M9).
- Demo match: **128057 (M7)**, a test match, so the model shown never saw it.

## Pipeline (each stage reads the previous stage's file and writes its own)
1. `src/download.py` – fetch from Hugging Face (revision `v1.2`).
2. `src/ingest.py` – JSON/npz → `outputs/<match>/positions_raw.parquet` (grid positions, no velocity), `ball.parquet`, `events.parquet`.
3. `src/smooth.py` – `positions_raw.parquet` → `positions.parquet` (the contract table). Savitzky–Golay (window 25 frames = 1 s, order 2) on x, y per continuous run of each player's track; vx, vy from the filter's derivative; speed > 12 m/s keeps the row but sets vx, vy, speed to NaN (12, not 10: a real sustained sprint in M7 peaks at ~10 m/s; glitches are far higher).
4. `src/frame_stats.py` runs `src/possession.py`, `src/shape.py`, `src/pitch_control.py` → `frame_stats.parquet` (25 fps). ~2.5 min per match. Check with `scripts/check_frame_stats.py`.
5. `src/features.py` → one row per ball event, all matches → `outputs/features.parquet` (20,346 rows, ~20 s). Check with `scripts/check_features.py`.
6. `src/train_shot_model.py` → `outputs/model/`: `shot_full.txt` (used for xT), `shot_ball.txt` (baseline), `metrics.json`, calibration plots. ~7 s. Plain run tunes on validation; `--test` scores the saved models on M7 + M9. Check with `scripts/check_shot_model.py`.
7. `src/threat.py` → `threat.parquet` (xT per action) and `momentum_a`, `momentum_b` added to `frame_stats.parquet`. Rerun it after stage 4, which rewrites that file without them. Check with `scripts/check_threat.py`.
8. `src/player_stats.py` → cumulative per-player stats per frame → `player_stats.parquet` (~3 s; needs stages 4 and 7). Check with `scripts/check_player_stats.py`.
9. `src/charts.py` → `pass_network.png`: one pitch per team and half (team B changes 10 players at half-time). Dots: average position while the team has the ball; lines: pairs with at least `charts.min_pair_passes` completed passes; labels: last 3 digits of player_id. The receiver is the teammate who acts next (estimate). Check with `scripts/check_charts.py`.
10. `src/export_web.py` (uses `src/calibration.py`, `src/camera.py`, `src/match_stats.py`) → `web/data/goal_N.mp4` + `goal_N.js` per goal (60 s before to 15 s after, config `web`) and `goals.js`, the menu (all gitignored). ~3.5 min per goal; `--goal N` builds one, `--data-only` skips the video: it reuses the crops saved with the clip (`goal_N_crops.npy`) so the rings still fit, and stops if the clip covers other frames. Open `web/index.html` from disk to play. Check with `scripts/check_web.py`. There is no separate renderer: `node scripts/record_demo.mjs` records the demo from the player, frame by frame in headless Chrome (goal 3) → `outputs/<match>/demo.mp4` (1080p) and `docs/demo.mp4` (720p, under 10 MB). `docs/` holds the README's pictures and is tracked; footage may be published with the dataset credit (decided 14 Dec 2026).

### Live demo
https://ivan-chongmx.github.io/SoccerMap/ is GitHub Pages serving the `gh-pages` branch: the files of `web/` plus goal 3's data, a `goals.js` that lists only goal 3, and its clip re-encoded (`-crf 33 -preset slow -g 25`, 29 MB) because GitHub refuses files over 100 MB. `main` still holds no clips or match data. After changing `web/`, copy the changed files to that branch.

### Web player
- Goal menu in the controls bar: M7's 5 goals, all in the 2nd half, numbered in match order. It lists only goals with both a clip and data. Goal 3 opens first.
- One data entry per video frame (25 fps). The player looks everything up by `requestVideoFrameCallback` mediaTime, so overlays cannot drift. The data files are scripts, not JSON, so the page works from `file://`.
- Momentum graph: A minus B, one value per second, drawn 1–2 s late so it never shows the future. Fixed scale `web.momentum_scale` (M7 runs from -3.04 to 2.67). The panel's two numbers are each team's xT gains over the last 3 minutes, so the line is their difference.
- Player card: click a player on the footage or a dot on the pitch (Escape or × closes). Numbers update once per second, up to 1 s late, never early. Heatmap (5 m cells, brightness relative to that player) and pass map face the same way as the main pitch: both halves are turned to the direction the team attacks in the half being shown. A pass arrow ends where the next event happens, so its tip is an estimate. Totals are not adjusted for minutes played.
- Pitch control graph: last 15 s, and its scale fits that window (ends printed at the right), so its areas are not the true shares; the numbers above it are.
- Camera: a smoothed crop that follows the ball. The black corners belong to the stitched panorama; what the crop cannot avoid fades to navy.
- Rings: own calibration in `calibration/<match>_<half>.yaml` (line crossings and feet marked by eye), because GSR `bbox_image` is up to ~45 px off. Feet error median ~8 px, max ~41 px in the panorama. Only M7's 2nd half is calibrated, with feet marked around goal 3: by eye, rings on the other goals are usable but looser on the left side of the pitch.

### Table contracts
- positions: match_id, half, frame, t_sec, player_id, team, team_side, role, x_m, y_m, vx, vy, speed
- ball: match_id, half, frame, x_m, y_m, status
- events: match_id, half, frame, label, team, team_side, player_id

`team` is "A"/"B" and stays the same across halves; `team_side` is "left"/"right" for that half.
- frame_stats: match_id, half, frame, possession ("A"/"B", missing = dead ball), then per team (`_a`/`_b`): width, length, line_height (m), compactness (m²), control (fraction, sums to 1). Stage 7 adds momentum_a, momentum_b.
- threat: match_id, event (row number in events), half, frame, label, team, player_id, before, after, xt, counted_frame
- player_stats: match_id, half, frame, player_id, distance (m), top_speed (m/s), passes, passes_judged (outcome known), passes_completed_est, shots, tackles, blocks, presses, xt_added

The positions table is the contract between data and analytics. A future vision pipeline must produce the same table.

## Analytics definitions (thresholds live in config.yaml)
- Possession: team of the last labelled ball action; switches on the other team's action; nearest player to the ball breaks ties (never needed in M7). The clock pauses on OUT/GOAL and on ball `status` 0, because some stoppages (often after a shot) have no OUT event. M7: 90.4 % agreement with `status` 1/2 (87.0 % / 93.7 % per half), A share 41.5 % vs provider 43.6 %. Not fully independent: ingest used the same status to name teams A/B. Report how often this agrees with the provider's ball `status` (1/2) as a validation figure in the README.
- Pitch control: Voronoi of the 22 players per frame, measured on a 1 m grid (nearest player owns the cell, exact ties split). Ignores player speed (stretch: speed-aware model).
- Team shape (exclude goalkeepers, clip to pitch): width, length, compactness = convex hull area, line height = mean distance of the 4 deepest outfielders from their own goal line (heuristic: assumes a back four).
- Momentum: rolling 3-minute sum of each team's xT **gains**; starts at 0 in each half; a gain counts once the next event has happened. Losses are left out because every attack without a shot ends at 0, so its xT sums to minus its starting chance: all 46 M7 attacks that passed 20 % without a shot came out negative. It mostly follows shots (correlation with the shot count difference 0.93; say so in the README).
- Distance = smoothed speed added up (adding the steps between positions gives about 8 % more for a typical M7 player; no ground truth to say which is right). High-speed distance and sprints were dropped from the card.
- Press (heuristic): an opposing outfielder within 3 m of the ball carrier and closing in faster than 1 m/s; presses by one player less than 1 s apart are one. Carrier = player of the last ball action, only while the ball is within 2 m of them (after a pass it has left them). M7: 674 (A 352, B 322); other closing speeds move it roughly between 510 and 750.
- Events without a player_id (9 in M7) are credited to nobody.
- Passes = PASS + HIGH PASS + CROSS. Pass completed (estimate): next ball action is by a teammate and is not OUT.
- Shots = SHOT + GOAL (a goal has no separate SHOT event). On target (estimate, no label in the data): a goal, or a shot whose next touch is the opposing goalkeeper, with the ball tipped out or still live for 1 s. M7: A 6 of 11, B 8 of 16. Known miss: a likely team A save at 2nd half frame 32022, where play stopped straight after, so A is probably one too low.
- Estimated stats are counted only once the next action has happened.

## Shot-likelihood model
- Rows: one per ball event except SHOT, GOAL (the action type would give the answer away) and OUT (play stopped, team unreliable). Label: acting team records a shot (or goal) within 10 s in the same half, even if the other team touched the ball in between. Share of positives: train 4.7 %, validation 5.1 %.
- 7 shots are logged in the shooter's own half, next to their own goal (provider errors, mostly clearances). They do not count as shots in the label; the match stats panel is not affected in M7, which has none.
- No feature may see the future: features use `positions_raw` (smoothing looks 0.5 s ahead), and no ball status or speeds (missing or faulty in M9/M10).
- Features (11): ball x, ball y, distance and angle to goal, action type, time since winning the ball (restarts at OUT, throw-ins, free kicks, and after a gap of 15 s or more between actions: a heuristic for unlogged stoppages, right in 22 of 25 cases in the 7 train/validation matches with dead-ball codes; long possessions are not capped); tracking, outfielders only: defenders in the ball–posts triangle, nearest defender distance, defensive compactness and line height, attackers ahead of the ball.
- LightGBM without class weights: they would inflate the probabilities, and xT subtracts them. Settings chosen by validation log loss; near-ties (0.0005) go to the simpler model. Split by match only (never by row). Tune on M2 + M10, report on M7 + M9.
- Baseline: same model with ball features only. Report AUC, log loss, Brier and a calibration plot.
- Results on test (M7 + M9), full / ball only / always the average: AUC 0.885 / 0.881 / 0.5, log loss 0.149 / 0.150 / 0.200, Brier 0.0417 / 0.0415 / 0.0479. **Player positions add no measurable gain**: the log loss difference is -0.0010, 95 % range -0.0050 to +0.0028 (5-minute blocks resampled). Distance to goal gives 64 % of the training gain. The full model stays in use because it was slightly better on validation.
- The guesses run low on M9 (average 3.5 % against 5.6 % real) and fit M7 (4.4 % for both). Do not retune on this: both are test matches.
- xT of an action = shot likelihood after − before (shot-based, not goal-based). After = the model's value at the next event if the same team acts; 1 if that is a SHOT or GOAL; 0 if the other team acts, the ball goes out, 15 s pass or the half ends. Shots and goals have no xT: the action just before them gets the credit.

## Conventions
- Python 3.14 in `.venv` (versions pinned in requirements.txt), pandas + pyarrow, numpy, scipy, ijson, lightgbm, scikit-learn, matplotlib, opencv-python, huggingface_hub. Pin versions in requirements.txt.
- All paths, match ids and thresholds in `config.yaml`. Every stage runnable as one command: `python -m src.<stage> --match 128057`.
- Generated files go in `outputs/` (gitignored). Raw data in `data/raw/` (gitignored). Never commit video or JSON data, except `docs/demo.mp4`.
- Small, typed functions; docstrings state units (metres, seconds, frames).
- Use player_id only. No player names or individual profiles.
- `tests/` holds small pytest checks on made-up data, run by GitHub Actions on every push to `main`. They must not need the dataset or `outputs/`.

## How to work in this repo
- One milestone per request. Run the output and show a quick check (a plot, row counts, a sample frame) before moving on.
- Do not start work listed under Non-goals.
- Explain non-obvious fixes in the commit message.
