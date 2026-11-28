"""
Play our capture team against other teams as both red and blue, and report the results.

Usage (from the repo root):
    python3 tools/evaluate.py --preset quick
"""

import argparse
import json
import os
import subprocess
import sys
import tempfile
import typing

PACAI_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'pacai')
OUR_TEAM = 'capture-team-student'
ALL_OPPONENTS = ['capture-team-baseline', 'capture-team-random', 'capture-team-dummy']

# Tournament limits: 3s per move, 15s startup, 1200 total moves (timeouts need process isolation).
LIMIT_ARGS = ['--isolation', 'process', '--agent-action-timeout', '3', '--agent-start-timeout', '15', '--max-turns', '1200']

# Each preset is a list of (board, number of games) plus the opponents to play.
# 'need_all' means every game has to be a win, otherwise a color just needs more wins than losses.
PRESETS: dict[str, dict[str, typing.Any]] = {
    'autograder': {
        'opponents': ['capture-team-baseline'],
        'boards': [('capture-default', 10)],
        'need_all': True,
    },
    'tournament': {
        'opponents': ALL_OPPONENTS,
        'boards': [('capture-default', 5)] + [(f"random-{seed}", 1) for seed in range(1, 7)],
        'need_all': False,
    },
    'quick': {
        'opponents': ALL_OPPONENTS,
        'boards': [('capture-default', 1), ('random-1', 1), ('random-2', 1)],
        'need_all': False,
    },
}

def game_args(color: str, opponent: str, board: str, seed: int) -> list[str]:
    """The pacai.capture arguments for one game."""

    red, blue = OUR_TEAM, opponent
    if (color == 'blue'):
        red, blue = opponent, OUR_TEAM

    return ['--red-team', red, '--blue-team', blue, '--board', board, '--seed', str(seed), '--num-games', '1'] + LIMIT_ARGS

def play_game(python: str, args: list[str], save_path: str) -> float | None:
    """Play one game. Returns the final score (negative = red won), or None if the game didn't run."""

    command = [python, '-m', 'pacai.capture'] + args + ['--ui', 'null', '--quiet', '--save-path', save_path]
    process = subprocess.run(command, cwd = PACAI_DIR, capture_output = True, text = True, check = False)

    if ((process.returncode != 0) or (not os.path.exists(save_path))):
        print(process.stderr.strip())
        return None

    with open(save_path, 'r', encoding = 'utf-8') as file:
        return json.load(file)['score']

def get_result(color: str, score: float | None) -> str:
    """W/L/T from our side. Red scores are negative, so flip them for red."""

    if (score is None):
        return 'error'

    if (color == 'red'):
        score = -score

    if (score > 0):
        return 'W'
    elif (score < 0):
        return 'L'

    return 'T'

def main() -> int:
    """Play every game in the preset, print a summary, and return the exit code."""

    parser = argparse.ArgumentParser(description = 'Play our capture team against other teams as red and blue.')
    parser.add_argument('--preset', choices = sorted(PRESETS.keys()), default = 'tournament',
            help = 'Which set of games to play (default: %(default)s).')
    parser.add_argument('--python', default = sys.executable,
            help = 'Python with the pacai requirements installed (default: the one running this script).')
    parser.add_argument('--games', type = int, default = None, metavar = 'N',
            help = "Play seeds 0..N-1 on each board (default: the preset's normal count).")
    options = parser.parse_args()

    preset = PRESETS[options.preset]
    games: list[dict[str, typing.Any]] = []

    with tempfile.TemporaryDirectory() as temp_dir:
        for opponent in preset['opponents']:
            for color in ['red', 'blue']:
                for (board, count) in preset['boards']:
                    if (options.games is not None):
                        count = options.games

                    for seed in range(count):
                        args = game_args(color, opponent, board, seed)
                        score = play_game(options.python, args, os.path.join(temp_dir, f"game_{len(games)}.json"))
                        result = get_result(color, score)

                        games.append({'opponent': opponent, 'color': color, 'result': result, 'args': args})
                        print(f"{opponent:<22} {color:<4} {board:<16} seed {seed:<2} {result}")

    failed = False

    print('\nResults:')
    for opponent in preset['opponents']:
        colors_won = []
        for color in ['red', 'blue']:
            results = [game['result'] for game in games if ((game['opponent'] == opponent) and (game['color'] == color))]
            wins = results.count('W')
            losses = results.count('L')

            if (preset['need_all']):
                won = (wins == len(results))
            else:
                won = (wins > losses)

            colors_won.append(won)
            print(f"  {opponent:<22} {color:<4} {wins}W {losses}L {results.count('T')}T {results.count('error')} errors")

        passed = all(colors_won)
        failed = failed or (not passed)
        print(f"  {opponent:<22} {'PASS' if passed else 'FAIL'}")

    non_wins = [game for game in games if (game['result'] != 'W')]
    print(f"\nNon-wins ({len(non_wins)}), replay from pacai/:")
    for game in non_wins:
        print(f"  {game['result']}: python3 -m pacai.capture {' '.join(game['args'])}")

    errors = any(game['result'] == 'error' for game in games)
    if (failed or errors):
        return 1

    return 0

if (__name__ == '__main__'):
    sys.exit(main())
