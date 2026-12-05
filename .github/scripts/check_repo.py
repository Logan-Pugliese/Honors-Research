"""Check tracked repository files without running project or notebook code."""

import ast
from fnmatch import fnmatchcase
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory


CODE_SUFFIXES = set(
    '.md .mdx .py .ipynb .js .ts .sh .sql .html .css .yml .yaml .toml .ini .cfg'.split()
)
SPECIAL_FILES = {
    '.gitignore', '.gitattributes', '.editorconfig', 'LICENSE',
}
ALLOW_FILE = Path('.gitguard-allow')
GITLEAKS_IGNORE = '.gitleaksignore'


def matches_pattern(path, pattern):
    # Match Git Guard: leading slash means root, bare patterns match basenames.
    if pattern.startswith('/'):
        return fnmatchcase('/' + path.as_posix(), pattern)
    return fnmatchcase(path.as_posix() if '/' in pattern else path.name, pattern)


def notebook_python(source):
    lines = source.split('\n')
    first_line = next((line.lstrip() for line in lines if line.strip()), '')
    if first_line.startswith('%%'):
        return ''  # The whole cell belongs to the magic, not Python.

    shell_continues = False
    for index, line in enumerate(lines):
        stripped = line.lstrip()
        if shell_continues or stripped.startswith('!'):
            command = line.removesuffix('\r')
            backslashes = len(command) - len(command.rstrip('\\'))
            lines[index] = '' if shell_continues else line[:len(line) - len(stripped)] + 'pass'
            shell_continues = backslashes % 2 == 1
        elif stripped.startswith('%'):
            lines[index] = line[:len(line) - len(stripped)] + 'pass'
    return '\n'.join(lines)


def check_notebook(path):
    try:
        cells = json.loads(path.read_text(encoding='utf-8'))['cells']
        if not isinstance(cells, list):
            raise TypeError
    except (OSError, ValueError, KeyError, TypeError):
        return [f'{path}: expected a valid notebook with a cells list']

    errors = []
    for number, cell in enumerate(cells, 1):
        label = f'{path}: cell {number}'
        if not isinstance(cell, dict):
            errors.append(f'{label}: expected a notebook cell')
            continue
        if cell.get('outputs') or cell.get('execution_count') is not None:
            errors.append(f'{label}: clear saved outputs and execution counts')
        if cell.get('cell_type') != 'code':
            continue
        try:
            source = cell['source']
            if isinstance(source, list):
                source = ''.join(source)
            if not isinstance(source, str):
                raise TypeError
            flags = ast.PyCF_ALLOW_TOP_LEVEL_AWAIT
            tree = compile(notebook_python(source), label, 'exec', flags=flags | ast.PyCF_ONLY_AST)
            compile(tree, label, 'exec', flags=flags)
        except SyntaxError as error:
            errors.append(f'{label}, line {error.lineno}: {error.msg}')
        except ValueError as error:
            errors.append(f'{label}: {error}')
        except (KeyError, TypeError):
            errors.append(f'{label}: expected Python source text')
    return errors


def main():
    root = subprocess.check_output(['git', 'rev-parse', '--show-toplevel'])
    os.chdir(os.fsdecode(root.removesuffix(b'\n')))
    entries = subprocess.check_output(['git', 'ls-files', '--stage', '-z'])
    errors = []
    paths = []
    ignore_files = set()
    # Reject a root ignore file even if it is not staged or is a dangling link.
    if os.path.lexists(GITLEAKS_IGNORE):
        ignore_files.add(Path(GITLEAKS_IGNORE))
    for entry in filter(None, entries.split(b'\0')):
        metadata, filename = entry.split(b'\t', 1)
        mode = metadata.split()[0]
        path = Path(os.fsdecode(filename))
        name = path.name.lower()
        if name == GITLEAKS_IGNORE:
            ignore_files.add(path)
        elif (name == '.env' or name.startswith(('.env.', 'id_rsa'))
              or name.endswith(('.pem', '.key', '.p12'))):
            errors.append(f'{path}: files named like secrets must not be tracked')
        elif mode not in (b'100644', b'100755'):
            errors.append(f'{path}: only regular files may be tracked')
        else:
            paths.append(path)

    for path in sorted(ignore_files):
        errors.append(f'{path}: remove this file; CI does not allow secret scan exceptions')

    patterns = []
    if ALLOW_FILE in paths:
        patterns = [
            line for line in ALLOW_FILE.read_text(encoding='utf-8').splitlines()
            if line and not line.startswith('#') and line != '```'
        ]

    python_files = []
    for path in paths:
        suffix = path.suffix.lower()
        if not (
            suffix in CODE_SUFFIXES or path.name in SPECIAL_FILES or path == ALLOW_FILE
            or fnmatchcase(path.name, 'requirements*.txt')
            or any(matches_pattern(path, pattern) for pattern in patterns)
        ):
            errors.append(f'{path}: not on the tracked file allowlist')
        if suffix == '.ipynb':
            errors.extend(check_notebook(path))
        elif suffix == '.py':
            python_files.append(os.path.join('.', path))

    if python_files:
        # Keep generated bytecode out of the repository, including during local runs.
        with TemporaryDirectory() as cache:
            env = dict(os.environ, PYTHONPYCACHEPREFIX=cache)
            result = subprocess.run([sys.executable, '-m', 'py_compile', *python_files], env=env)
            if result.returncode:
                errors.append('Python file syntax check failed')

    for error in errors:
        print(error, file=sys.stderr)
    return bool(errors)


if __name__ == '__main__':
    sys.exit(main())
