"""Run from the repository root with a full Git checkout."""
import json
import subprocess
from pathlib import Path


def git(*args):
    return subprocess.check_output(['git', *args], text=True).strip()


def require_text(record, key):
    if not isinstance(record.get(key), str) or not record[key].strip():
        raise ValueError(f'Missing or invalid {key}')


def project(folder):
    manifest = folder / 'research.json'
    data = json.loads(manifest.read_text())
    for key in ('title', 'question', 'overview', 'phase', 'status'):
        require_text(data, key)
    for key in ('next', 'update'):
        if key in data:
            require_text(data, key)
    if data['status'] not in ('Ongoing', 'Parked', 'Planned', 'Completed', 'Archived'):
        raise ValueError('Unknown status')
    figures = data.get('figures', [])
    if not isinstance(figures, list):
        raise ValueError('Expected figures array')
    if len(figures) > 3:
        raise ValueError('Include at most three figures per project')
    for figure in figures:
        for key in ('path', 'alt', 'caption'):
            require_text(figure, key)
        path = folder / figure['path']
        if (Path(figure['path']).is_absolute() or '..' in path.parts
                or not path.resolve().is_relative_to(folder.resolve())
                or path.suffix.lower() not in ('.png', '.webp', '.jpg', '.jpeg', '.gif', '.svg')
                or not path.is_file()):
            raise ValueError(f'Invalid figure: {path}')
        git('ls-files', '--error-unmatch', '--', str(path))
    # Publishing metadata alone shouldn't reset all experiment dates.
    updated = git('log', '-1', '--format=%ct', '--', str(folder), f':(exclude){manifest}')
    if not updated:
        updated = git('log', '-1', '--format=%ct', '--', str(folder))
    return dict(data, id=folder.name, updated=int(updated)*1000,
                brief=(folder / 'README.md').exists(),
                protocol=(folder / 'EXPERIMENTS.md').exists(), figures=figures)


projects = []
for folder in sorted(Path('.').iterdir()):
    if not folder.is_dir() or folder.name.startswith('.') or folder.name == 'journal':
        continue
    if not (folder / 'research.json').exists() and not (folder / 'EXPERIMENTS.md').exists():
        continue
    try:
        projects.append(project(folder))
    except Exception as error:
        raise ValueError(f'{folder}/research.json: {error}') from error
if not projects:
    raise ValueError('Empty research index')
print(json.dumps(dict(revision=git('rev-parse', 'HEAD'), projects=projects), indent=2))
