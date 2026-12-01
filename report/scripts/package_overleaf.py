"""Create a self-contained editable Overleaf ZIP; no build products or secrets."""
from pathlib import Path
import zipfile
ROOT=Path(__file__).resolve().parents[1]
paths=[ROOT/'main.tex',ROOT/'README.md']
for name in ['figures','data','scripts']:
    paths.extend(p for p in (ROOT/name).rglob('*') if p.is_file()
                 and '__pycache__' not in p.parts and p.suffix not in ('.pyc','.pyo'))
with zipfile.ZipFile(ROOT/'overleaf.zip','w',zipfile.ZIP_DEFLATED) as archive:
    for p in sorted(paths):archive.write(p,p.relative_to(ROOT))
print(f'{len(paths)} files; {(ROOT/"overleaf.zip").stat().st_size/1e6:.2f} MB')
