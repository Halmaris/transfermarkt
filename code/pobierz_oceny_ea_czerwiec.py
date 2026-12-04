"""Download the dated June EA ratings snapshot."""
import csv
import io
import json
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen

COMMIT = '5f2f8c65d05019e30dfdc07d5492ac93bab87b21'
REPO = 'jamesmgg/worldcup26'
RAW = Path(__file__).resolve().parents[1] / 'private/data/FIFA/raw'


def download(url):
    """Retry transient download errors."""
    for i in range(4):
        try:
            with urlopen(Request(url, headers={'User-Agent': 'football-valuation-research'}), timeout=45) as resp:
                return resp.read()
        except URLError:
            if i == 3:
                raise
            time.sleep(2 ** i)


def main(raw=RAW):
    meta = json.loads(download(f'https://api.github.com/repos/{REPO}/commits/{COMMIT}'))
    parent = meta['parents'][0]['sha']
    files = [f['filename'] for f in meta['files'] if f['filename'].startswith('src/data/teams/')]
    refs = [(rev, f) for rev in (parent, COMMIT) for f in files]

    def load(item):
        rev, f = item
        return download(f'https://raw.githubusercontent.com/{REPO}/{rev}/{f}')

    raw.mkdir(parents=True, exist_ok=True)
    out = raw / 'fc26_wc_june.zip'
    tmp = out.with_suffix('.part')
    with ThreadPoolExecutor(max_workers=4) as pool:
        contents = dict(zip(refs, pool.map(load, refs)))
    csvbuf = io.StringIO()
    writer = csv.writer(csvbuf)
    attrs = ['pace', 'shooting', 'passing', 'dribbling', 'defending', 'physical']
    writer.writerow(['date_observed', 'national_team', 'player_name', 'club_name', 'league_label',
                     'position', 'overall', *attrs])
    with zipfile.ZipFile(tmp, 'w', compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr('commit.json', json.dumps(meta, ensure_ascii=False))
        for f in files:
            for rev in (parent, COMMIT):
                z.writestr(f'{rev}/{Path(f).name}', contents[rev, f])
            current = json.loads(contents[COMMIT, f])
            previous = {p['name']: p for p in json.loads(contents[parent, f])['players']}
            for p in current['players']:
                old = previous[p['name']]
                # Without provenance, only a changed row establishes an author match.
                if old['rating'] == p['rating'] and old.get('attrs') == p.get('attrs'):
                    continue
                values = p.get('attrs') or {}
                writer.writerow(['2026-06-17', current['name'], p['name'], p['club'],
                                 p['league'], p['position'], p['rating'],
                                 *[values.get(a, '') if p['position'] != 'GK' else '' for a in attrs]])
        z.writestr('verified_changes.csv', csvbuf.getvalue())
    tmp.replace(out)
    print(out, len(csvbuf.getvalue().splitlines()) - 1)


if __name__ == '__main__':
    main()
