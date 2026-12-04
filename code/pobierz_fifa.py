"""Download versioned FIFA and EA archives and record checksums."""
import argparse
import csv
import hashlib
import shutil
import zipfile
from pathlib import Path
from urllib.request import Request, urlopen

from pobierz_oceny_ea_czerwiec import COMMIT, REPO, main as pobierz_czerwiec

DIRECTORY = Path(__file__).resolve().parents[1] / 'private/data/FIFA'
GHIMIRE = 'ghimireprashant/fifa-players-data'
NYAGAMI24 = 'nyagami/fc-24-players-database-and-stats-from-easports'
ARCHIVES = [
    ('fifa23','stefanoleone992/fifa-23-complete-player-dataset',1,'Historyczne aktualizacje FIFA 15–23; pliki legacy powtarzają wersje.'),
    ('fifa23_march',GHIMIRE,1,'Aktualizacja gry z 7 marca 2023.'),
    ('fifa23_april8',GHIMIRE,3,'Aktualizacja gry z 6 kwietnia 2023.'),
    ('fifa23_april20',GHIMIRE,4,'Aktualizacja gry z 17 kwietnia 2023.'),
    ('fc24','stefanoleone992/ea-sports-fc-24-complete-player-dataset',4,'Wybór FC24, poprzednie edycje są już w archiwum FIFA 15–23.'),
    ('fc24_ea_oct',NYAGAMI24,1,'Publikacja katalogu EA 9 października 2023.'),
    ('fc24_march',GHIMIRE,6,'FC24 nr 240033; data publikacji 24 marca 2024.'),
    ('fc24_ea',NYAGAMI24,4,'Wykluczono z panelu. W męskim pliku jest 11484 wierszy dla 62 identyfikatorów.'),
    ('fc25_launch','nyagami/ea-sports-fc-25-database-ratings-and-stats',5,'Publikacja katalogu EA 26 września 2024.'),
    ('fc25_june','aniss7/fifa-player-data-from-sofifa-2025-06-03',1,'Aktualizacja gry z 3 czerwca 2025.'),
    ('fc25_august','sametozturkk/ea-sports-fc-25-real-player-data-sofifa-merge',1,'Aktualizacja gry z 17 lipca 2025.'),
    ('fc26_launch','rovnez/fc-26-fifa-26-player-data',3,'Aktualizacja gry z 19 września 2025.'),
    ('fc26_march','justdhia/ea-sports-fc-26-player-ratings',1,'Publikacja katalogu EA 18 marca 2026.'),
    ('fc26_april','flynn28/eafc26-player-database',2,'Plik kobiet zachowany. U 16228 mężczyzn OVR i klub są identyczne z marcowym.'),
]


def sha256(path):
    """Hash large files in blocks."""
    h = hashlib.sha256()
    with path.open('rb') as src:
        for chunk in iter(lambda: src.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def main(directory=DIRECTORY):
    raw = directory / 'raw'
    raw.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, slug, version, note in ARCHIVES:
        path = raw / (name + '.zip')
        url = f'https://api.kaggle.com/v1/datasets/download/{slug}?datasetVersionNumber={version}'
        if not path.exists():
            tmp = path.with_suffix('.part')
            with urlopen(Request(url, headers={'User-Agent': 'football-valuation-research'}), timeout=90) as resp, tmp.open('wb') as out:
                shutil.copyfileobj(resp, out)
            with zipfile.ZipFile(tmp) as z:
                if z.testzip() is not None:
                    raise IOError(f'Uszkodzone archiwum {tmp}')
            tmp.replace(path)
        with zipfile.ZipFile(path) as z:
            rows.append([path.name, path.stat().st_size, sha256(path), len(z.namelist()), version,
                         f'https://www.kaggle.com/datasets/{slug}/versions/{version}', url, note])
    path = raw / 'fc26_wc_june.zip'
    if not path.exists():
        pobierz_czerwiec(raw)
    with zipfile.ZipFile(path) as z:
        rows.append([path.name,path.stat().st_size,sha256(path),len(z.namelist()),COMMIT,
                     f'https://github.com/{REPO}/commit/{COMMIT}', '',
                     'Odczyt katalogu EA 17 czerwca 2026, tylko kadrowicze o udokumentowanej zmianie (812); brak ID EA.'])
    with (directory / 'zrodla.csv').open('w', encoding='utf-8', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['archive', 'bytes', 'sha256', 'files', 'version', 'source', 'download', 'remarks'])
        writer.writerows(rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--katalog', type=Path, default=DIRECTORY)
    main(parser.parse_args().katalog)
