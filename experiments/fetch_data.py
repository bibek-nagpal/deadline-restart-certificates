"""Download one authoritative SATLIB input with archive and instance checksums."""
from pathlib import Path
import hashlib,io,tarfile,urllib.request
from restart_certification.paths import INSTANCE
URL='https://www.cs.ubc.ca/~hoos/SATLIB/Benchmarks/SAT/RND3SAT/uf50-218.tar.gz'
ARCHIVE_SHA='a40862e52dfdce78620b037254579a02dbda8182d2879433658a4c15cb00327c'
INSTANCE_SHA='cf33c163b99d2a10e25dff937fdc76db79e45079116c0890d130219666fd3ba5'
def check_instance():
    if not INSTANCE.is_file():raise FileNotFoundError('Run python experiments/run.py fetch-data first, or set DRC_INSTANCE')
    if hashlib.sha256(INSTANCE.read_bytes()).hexdigest()!=INSTANCE_SHA:raise ValueError('SATLIB instance checksum mismatch')
    return INSTANCE
def main():
    if INSTANCE.exists():return check_instance()
    request=urllib.request.Request(URL,headers={'User-Agent':'deadline-restart-certificates-reproduction/1.0'})
    with urllib.request.urlopen(request,timeout=90) as response:payload=response.read()
    if hashlib.sha256(payload).hexdigest()!=ARCHIVE_SHA:raise ValueError('SATLIB archive checksum mismatch')
    with tarfile.open(fileobj=io.BytesIO(payload),mode='r:gz') as archive:
        matches=[m for m in archive.getmembers() if m.isfile() and Path(m.name).name=='uf50-01.cnf']
        if len(matches)!=1:raise ValueError('Expected exactly one matching SATLIB member')
        data=archive.extractfile(matches[0]).read()
    if hashlib.sha256(data).hexdigest()!=INSTANCE_SHA:raise ValueError('SATLIB instance checksum mismatch')
    INSTANCE.parent.mkdir(parents=True,exist_ok=True);INSTANCE.write_bytes(data)
    print('Downloaded and checksum-verified SATLIB uf50-01.cnf')
    return INSTANCE
