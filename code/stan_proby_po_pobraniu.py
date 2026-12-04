"""Build the common player panel and count observations by split."""

import argparse
import csv
import os
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile

from panel_polroczny import BASE, next_half, rows, split


def wait_for_archive(directory, pid):
    archive = directory / 'zdarzenia.zip'
    while not archive.exists():
        if pid is None:
            raise FileNotFoundError(archive)
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            if not archive.exists():
                raise RuntimeError('Proces pobierania zakończył się bez końcowego ZIP. Sprawdź wykaz braków.')
        time.sleep(30)
    # The downloader verifies the archive CRC before publication.
    with (directory / 'indeks/ligi_sezony.csv').open() as stream:
        expected = {r['event_file'] for r in csv.DictReader(stream) if int(r['available_matches']) > 0}
    with ZipFile(archive) as z:
        files = z.namelist()
    if set(files) != expected or len(files) != len(expected):
        raise ValueError('Lista sezonów w ZIP różni się od katalogu z pobrania.')


def verify_coverage(out, calendar):
    # Verify event coverage for each competition–season before linking players.
    expected = defaultdict(set)
    with calendar.open() as stream:
        for row in csv.DictReader(stream):
            expected[row['competition_id'], row['season_id']].add(row['match_id'])
    with (out / 'statsbomb_pokrycie_wystepow.csv').open() as stream:
        found = {(r['competition_id'], r['season_id']): int(r['found_matches']) for r in csv.DictReader(stream)}
    if found != {k: len(v) for k, v in expected.items()}:
        raise ValueError('W co najmniej jednym ligosezonie liczba odzyskanych ID różni się od indeksu meczów.')
    return len(set.union(*expected.values()))


def write_counts(panel, out):
    counts, players, keys = Counter(), defaultdict(set), set()
    for r in rows(panel):
        pid, day = r['tm_id'], r['t']
        if (pid, day) in keys:
            raise ValueError(f'Powtórzona obserwacja {pid}, {day}')
        keys.add((pid, day))
        if r['status'] != 'włączony':
            continue
        if r['zbior'] != split(day) or r['h'] != next_half(day) or r['h'] > '2026-06-30':
            raise ValueError(f'Niezgodna data lub przydział do zbioru dla {pid}, {day}')
        if r['tm_data_t'] > day or r['fifa_data'] > day or r['tm_data_h'] > r['h']:
            raise ValueError(f'Niezgodna data źródłowa dla {pid}, {day}')
        for group in (r['grupa'], 'łącznie'):
            for subset in (r['zbior'], 'łącznie'):
                counts[subset, group] += 1
                players[subset, group].add(pid)
    with out.with_suffix('.tmp').open('w', newline='') as stream:
        w = csv.writer(stream)
        w.writerow(['zbior', 'grupa', 'obserwacje_zawodnik_polrocze', 'unikalni_zawodnicy'])
        for subset in ('uczący', 'walidacyjny', 'testowy', 'łącznie'):
            for group in ('z pola', 'bramkarze', 'łącznie'):
                w.writerow([subset, group, counts[subset, group], len(players[subset, group])])
    out.with_suffix('.tmp').replace(out)
    print(out.read_text(), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=BASE)
    parser.add_argument('--czekaj-na-pid', type=int, help='PID działającego skryptu R pobierającego dane.')
    parser.add_argument('--lokalne-csv', action='store_true',
                        help='Użyj całego katalogu sezonowych CSV, również podczas pakowania do ZIP.')
    args = parser.parse_args()
    root = args.root
    directory = root / 'StatsBomb'
    if args.lokalne_csv and not (directory/'zdarzenia.zip').is_file():
        with (directory/'indeks/ligi_sezony.csv').open() as stream:
            files = [r['event_file'] for r in csv.DictReader(stream) if int(r['available_matches'])>0]
        missing = [name for name in files if not (directory/'sezony'/name).is_file()]
        if missing or not files:
            raise ValueError(f'Niepełny katalog lokalnych CSV: {missing}')
    else:
        wait_for_archive(directory, args.czekaj_na_pid)
    out = root / 'Proba/po_pobraniu'
    folder = Path(__file__).resolve().parent
    subprocess.run([sys.executable, folder / 'indeks_wystepow_statsbomb_tm.py', '--root', root, '--out', out], check=True)
    n = verify_coverage(out, root / 'StatsBomb/indeks/kluby_mecze_do_2026-06-30.csv')
    print(f'Potwierdzono zdarzenia dla {n} różnych meczów.', flush=True)
    panel = out / 'panel_polroczny.csv.gz'
    subprocess.run([sys.executable, folder / 'panel_polroczny.py', '--sb', out / 'statsbomb_tm.csv.gz',
                    '--tm', root / 'Transfermarkt/do_2026-06-30/wyceny.csv.gz',
                    '--fifa', root / 'Proba/fifa_tm.csv.gz', '--wynik', panel], check=True)
    write_counts(panel, out / 'liczebnosci_zbiorow.csv')


if __name__ == '__main__':
    main()
