"""Build a public upload folder and ZIP from an explicit file allowlist."""
from pathlib import Path
import shutil
import zipfile

ROOT=Path(__file__).resolve().parents[1]
NAME='pr2-algorithmic-manipulation'
FILES=('README.md','LICENSE','NOTICE','.gitignore','requirements.txt',
       'requirements-tested.txt','pyproject.toml')
DIRS=('mujoco_demo','tests','scripts','docs','report','.github')


def release_files():
    for name in FILES:
        yield ROOT/name
    for name in DIRS:
        for path in sorted((ROOT/name).rglob('*')):
            if path.is_file() and not any(p in ('__pycache__','build') for p in path.relative_to(ROOT).parts) and path.suffix not in ('.pyc','.pyo'):
                if path.is_symlink():raise RuntimeError(f'Symlink requires review: {path}')
                yield path


def main():
    destination=ROOT/'dist'/NAME
    if destination.exists():
        raise SystemExit(f'{destination} exists; choose a fresh output by moving it first.')
    destination.mkdir(parents=True)
    files=list(release_files())
    for source in files:
        relative=source.relative_to(ROOT)
        target=destination/relative;target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(source,target)
    output=ROOT/'dist'/f'{NAME}.zip'
    with zipfile.ZipFile(output,'w',zipfile.ZIP_DEFLATED) as archive:
        for source in files:
            archive.write(source,Path(NAME)/source.relative_to(ROOT))
    print(f'{len(files)} files; {output.stat().st_size/1e6:.1f} MB compressed')
    print(destination)
    print(output)


if __name__=='__main__':main()
