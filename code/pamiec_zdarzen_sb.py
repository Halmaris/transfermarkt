"""Identify each event extract by its uncompressed content."""
import hashlib
import zipfile
from contextlib import contextmanager
from pathlib import Path

import fcntl


@contextmanager
def source_stream(path, member):
    if member:
        with zipfile.ZipFile(path) as archive, archive.open(member) as handle:
            yield handle
    else:
        with Path(path).open('rb') as handle:
            yield handle


def source_key(path, member=''):
    # Hash uncompressed CSV bytes so archived and loose seasons agree.
    digest=hashlib.sha256()
    with source_stream(path,member) as handle:
        for block in iter(lambda:handle.read(2**20),b''):
            digest.update(block)
    return digest.hexdigest()


@contextmanager
def lock_season(folder, key):
    locks=folder/'.locks'
    locks.mkdir(parents=True,exist_ok=True)
    with (locks/('_'.join(map(str,key))+'.lock')).open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock,fcntl.LOCK_UN)
