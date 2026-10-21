"""Hash all release files; exclude only documented local build/download caches."""
from pathlib import Path
import hashlib,json
from restart_certification.paths import ROOT
def excluded(path):
    rel=path.relative_to(ROOT)
    return (rel.as_posix()=='FILE_MANIFEST.json' or any(x in ['build','.git','.venv','__pycache__'] for x in rel.parts)
      or any(x.endswith('.egg-info') for x in rel.parts) or rel.parts[:2]==('data','cache') or path.suffix in ['.pyc','.aux','.log','.blg','.out','.gz'])
def current():
    return {p.relative_to(ROOT).as_posix():dict(bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in sorted(ROOT.rglob('*')) if p.is_file() and not excluded(p)}
def main(create=False):
    path=ROOT/'FILE_MANIFEST.json';files=current()
    if create:
        path.write_text(json.dumps(dict(algorithm='SHA-256',exclusions=['FILE_MANIFEST.json (self)','build/**','.git/**','.venv/**','**/__pycache__/**','**/*.egg-info/**','data/cache/**','TeX intermediate files'],files=files),indent=2)+'\n')
    else:
        expected=json.loads(path.read_text())['files']
        if files!=expected:
            differences=[k for k in files.keys()|expected.keys() if files.get(k)!=expected.get(k)]
            raise AssertionError('Manifest mismatch: '+', '.join(sorted(differences)))
    print(f'Checked {len(files)} release files')
    return dict(files=len(files),bytes=sum(v['bytes'] for v in files.values()),matched=True)
