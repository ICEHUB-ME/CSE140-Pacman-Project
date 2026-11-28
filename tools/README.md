# tools

## evaluate.py

Plays our capture team (`capture-team-student`) against other teams as both red and blue,
prints the win counts for each color, and lists every game we didn't win with a command to replay it.

### Setup

From the repo root:

```sh
python3 -m venv .venv
source .venv/bin/activate
pip install -r pacai/requirements.txt
```

`.venv` isn't in any `.gitignore` here, so don't `git add` it (or make the venv outside the repo).

### Running

```sh
python3 tools/evaluate.py --preset quick
```

| Preset | Opponents | Games per color | Passes when |
|---|---|---|---|
| `autograder` | baseline | 10 on capture-default | every game is a win |
| `tournament` (default) | baseline, random, dummy | 5 on capture-default + 1 on each of random-1 .. random-6 | more wins than losses as red AND as blue |
| `quick` | baseline, random, dummy | 1 each on capture-default, random-1, random-2 | same as tournament |

`--python PATH` picks the interpreter used to run the games (default: the one running the script).

Every game uses the tournament limits: `--isolation process --agent-action-timeout 3 --agent-start-timeout 15 --max-turns 1200`.
Game N on a board uses `--seed N`, so results are reproducible. Each non-win is printed with the full
`python3 -m pacai.capture ...` command; run it from inside `pacai/` to watch the game.

The script exits with 1 if any opponent is a FAIL or a game fails to run, otherwise 0.

Results come straight from the engine's score. Note that the engine currently gives the winning score to a team that
crashes or times out (`process_agent_crash()` in `pacai/pacai/capture/gamestate.py`, line 136), so a crash by either
side can show up as the wrong result here.

## Before submitting

1. From the repo root, run the presubmit checks (they only read files):

   ```sh
   python3 tools/presubmit.py
   ```

   This checks `pacai/pacai/student/capture.py` for `from X import Y` imports, imports of other `pacai.student`
   modules (only `capture.py` is submitted), `print()` calls, and a nonzero `exploration_rate` in `create_team()`
   (`training = True` is intentional), checks that `capture-team.txt` is one alphanumeric word, and runs pylint
   with `pacai/.pylintrc`. It exits with 1 if anything fails.

2. If everything passes, submit from inside `pacai/` (the paths are relative to it):

   ```sh
   cd pacai
   python3 -m autograder.run.submit pacai/student/capture.py pacai/student/capture-team.txt
   ```
