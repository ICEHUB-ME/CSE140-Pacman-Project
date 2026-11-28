# Capture agent quickstart

## 1. Setup

From the repo root (only needed once):

```sh
# Mac/Linux
python3 -m venv .venv
source .venv/bin/activate
pip install -r pacai/requirements.txt
```

```bat
:: Windows
py -m venv .venv
.venv\Scripts\activate
pip install -r pacai\requirements.txt
```

`.venv` isn't in any `.gitignore`, so don't commit it. On Windows, use `py` wherever these notes say `python3`.

## 2. Watch a game (from inside `pacai/`)

```sh
python3 -m pacai.capture --red-team capture-team-student --blue-team capture-team-baseline
```

## 3. Test your changes (from the repo root)

```sh
python3 tools/evaluate.py --preset quick                   # ~30s: baseline/random/dummy, 3 boards, both colors
python3 tools/evaluate.py --preset autograder --games 30   # before pushing: 30 games per color vs baseline
```

It prints W/L/T per color, PASS/FAIL per opponent, and a replay command for each game we didn't win (exit 1 on a FAIL).
`--preset tournament` (the default) is the real tournament layout: capture-default plus random-1 to random-6.

## 4. Before submitting

```sh
python3 tools/presubmit.py
cd pacai
python3 -m autograder.run.submit pacai/student/capture.py pacai/student/capture-team.txt
```

`presubmit.py` checks imports, `print()` calls, `exploration_rate`, `capture-team.txt`, and pylint. Everything should say PASS.

## Where to put your code

Everything goes in `pacai/pacai/student/capture.py` (it's the only file that gets submitted).

- Offense: `OffensiveCaptureAgent.get_action()`. It scores each legal move and calls `_select_action()`.
- Defense: `DefensiveCaptureAgent._get_defensive_action()`. The offensive agents switch to it when `_should_defend()` says so.
- Learning: `_ApproximateQLearningAgent` (weights * features). Features are in `_capture_rl_features()`.

Helpers in `_CaptureAgent`:

- `_distance(a, b)`: maze distance.
- `_is_home_side(pos)`: True if the tile is on our side.
- `_team_row_region(pos)`: 0/1 for which half of the board (by row), flipped for blue.
- `_likely_invaders(state)`: where invaders probably are on our side, plus a confidence.
- `_hidden_ghost_risk(state, pos)`: chance a hidden enemy ghost is near a tile.
- `_dead_end_depth` / `_dead_end_exit(pos)`: dead-end tiles and the way out.
- `_select_action(state, scores)` / `_best_action(scores)`: best move from `{action: score}`, ties broken by a mirrored compass order.
- `_tie_key(pos)`: tile coordinates as seen from our side, for breaking ties between tiles.

Blue's board is red's rotated 180 degrees. For any new tie-break, use `_best_action()` for moves and
`_tie_key()` as the second sort key for tiles (e.g. `min(tiles, key = lambda t: (cost(t), self._tie_key(t)))`),
so red and blue stay symmetric. `get_action_full()` catches exceptions and plays a random move, so a bug costs one
move instead of the game. Don't print anything, since agent output is published.

## Known issues

- Blue loses to baseline on capture-default seeds 4, 6, 15, 26 (red wins all 30). To watch one, from `pacai/`:
  `python3 -m pacai.capture --red-team capture-team-baseline --blue-team capture-team-student --board capture-default --seed 4 --num-games 1 --isolation process --agent-action-timeout 3 --agent-start-timeout 15 --max-turns 1200`
- The engine gives the win to a team that crashes or times out (`process_agent_crash()` in
  `pacai/pacai/capture/gamestate.py`, line 136, negates the already negative `CRASH_POINTS`), so `evaluate.py`
  can show the wrong result for crash games.
