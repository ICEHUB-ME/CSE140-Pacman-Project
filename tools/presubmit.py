""" Checks to run before submitting the capture agent (doesn't change any files). Run: python3 tools/presubmit.py """

import ast
import os
import re
import subprocess
import sys

PACAI_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'pacai')
CAPTURE_PATH = os.path.join(PACAI_DIR, 'pacai', 'student', 'capture.py')
TEAM_NAME_PATH = os.path.join(PACAI_DIR, 'pacai', 'student', 'capture-team.txt')

def check_from_imports(tree: ast.Module) -> list[str]:
    """ The course style only allows full-module imports. """

    return [f"line {node.lineno}: from {node.module} import ..." for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)]

def check_student_imports(tree: ast.Module) -> list[str]:
    """ Only capture.py gets submitted, so it can't import other pacai.student modules. """

    return [f"line {node.lineno}: import {alias.name}" for node in ast.walk(tree) if isinstance(node, ast.Import)
            for alias in node.names if (alias.name.startswith('pacai.student.') and (alias.name != 'pacai.student.capture'))]

def check_prints(tree: ast.Module) -> list[str]:
    """ Agent output gets published in the tournament, so there shouldn't be any print() calls. """

    return [f"line {node.lineno}: print()" for node in ast.walk(tree)
            if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and (node.func.id == 'print'))]

def check_create_team(tree: ast.Module) -> list[str]:
    """ Submitted agents shouldn't explore (training = True is fine, the agents keep learning on purpose). """

    functions = [node for node in tree.body if (isinstance(node, ast.FunctionDef) and (node.name == 'create_team'))]
    if (len(functions) == 0):
        return ['no create_team() function found']

    problems = []
    for node in ast.walk(functions[0]):
        if ((not isinstance(node, ast.keyword)) or (not isinstance(node.value, ast.Constant))):
            continue

        if ((node.arg == 'exploration_rate') and (node.value.value != 0)):
            problems.append(f"line {node.value.lineno}: exploration_rate = {node.value.value!r}")

    return problems

def check_team_name() -> list[str]:
    """ capture-team.txt should hold exactly one alphanumeric word. """

    with open(TEAM_NAME_PATH, 'r', encoding = 'utf-8') as file:
        words = file.read().split()

    if ((len(words) != 1) or (re.fullmatch(r'[A-Za-z0-9]+', words[0]) is None)):
        return [f"expected one alphanumeric word, found: {words}"]

    return []

def check_pylint() -> list[str]:
    """ Run pylint with the course config (from inside pacai/ so the package imports resolve). """

    command = [sys.executable, '-m', 'pylint', '--rcfile', '.pylintrc', os.path.join('pacai', 'student', 'capture.py')]
    process = subprocess.run(command, cwd = PACAI_DIR, capture_output = True, text = True, check = False)

    if (process.returncode == 0):
        return []

    return [line for line in (process.stdout + process.stderr).splitlines() if (line.strip() != '')]

def main() -> int:
    """ Run every check and return 1 if any of them failed. """

    with open(CAPTURE_PATH, 'r', encoding = 'utf-8') as file:
        tree = ast.parse(file.read(), filename = CAPTURE_PATH)

    checks = [
        ('no "from X import Y"', check_from_imports(tree)),
        ('no other pacai.student imports', check_student_imports(tree)),
        ('no print() calls', check_prints(tree)),
        ('create_team() exploration_rate is 0', check_create_team(tree)),
        ('capture-team.txt is one alphanumeric word', check_team_name()),
        ('pylint (pacai/.pylintrc)', check_pylint()),
    ]

    for (name, problems) in checks:
        print(f"{'PASS' if (len(problems) == 0) else 'FAIL'}  {name}")
        for problem in problems:
            print(f"        {problem}")

    if (any(len(problems) > 0 for (_, problems) in checks)):
        return 1

    return 0

if (__name__ == '__main__'):
    sys.exit(main())
