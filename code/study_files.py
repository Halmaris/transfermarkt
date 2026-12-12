"""Locate shared copies of identical files in the archived study."""

import csv
from functools import cache
from pathlib import Path


@cache
def _shared_paths(index):
    with index.open(encoding='utf-8', newline='') as stream:
        return {row['path']: row['shared_path'] for row in csv.DictReader(stream)}


def input_file(path):
    """Resolve an archived input; newly generated files take precedence."""
    path = Path(path)
    if path.is_file():
        return path
    logical = path.resolve()
    for root in logical.parents:
        index = root/'shared-inputs.csv'
        if index.is_file():
            shared = _shared_paths(index).get(logical.relative_to(root).as_posix())
            if shared is not None:
                return root/shared
            break
    return path
