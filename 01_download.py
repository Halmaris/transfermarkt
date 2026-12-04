"""Acquire the versioned Transfermarkt and EA archives and run the licensed StatsBomb download."""

import argparse
import csv
import gzip
import hashlib
import io
import json
import re
import shutil
import tempfile
import time
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen

# Download the study archives of valuations, injuries and club memberships.

TM_COMMIT = 'da9227e1f42baf74561324290dbf1ad2e3c00edd'
R2 = 'https://pub-e682421888d945d684bcae8890b0ec20.r2.dev/data'
# Pin checksums because archive URLs can serve revised data.
CHECKSUMS = {
    'player_valuations.csv.gz': '608e32e5ad2231074f3505c469ad727be66d7e6efda6af918afd85379439631d',
    'players.csv.gz': 'd22e407981d5b51a79bf8ff59835729f3526f7dc3495a6d8ed2f852ed2e86403',
    'clubs.csv.gz': 'aa57ab56e87faffaea1e8697439a32caf10116d8f2f2dfb3a57193c0bb1d641b',
    'competitions.csv.gz': '8924ddfbc0e9989f4a42a3c32ebb6faa671614625086d7fa84353f955352ea88',
    'games.csv.gz': '142561989017d379bcf9e72bad0b87e0996bae0e7b710ebb3def9255f464c741',
    'transfers.csv.gz': '90326983daf7e6ac7aabdfe62b90936d9bf1dd2171e53dec75c3751eb1620a83',
    'appearances.csv.gz': 'e096c2b158fc3d52c4550526c4d4850dd62f31007652f4bcae112eadb1646802',
    'player_market_value.csv': 'e9e1868c883f0f40559127a407f5755c6a7f2e1ded1b4cec842d9185c4edb984',
    'player_performances.csv': '21eda6556654478fe986de8972d3b94aea6551ebcd74d5eb153b65edb53d132b',
    'player_profiles.csv': '7ef9afbacf97577d099f21a0ef0ea0d46381bd4806a119f095b9562762a20096',
    'player_injuries.csv': 'fab7edd70cd4be43c682172a3d7ac8c63dc8e119cd2c90ec2acd8a8f801bf192',
    'player_injuries_updated_20260929.csv': 'c622ed5684ec42e456ee23a9f5a78d61f74293d55e38882a7829ad71fb40d815',
    'team_competitions_seasons.csv': '83f06c8108e87d74ebccd7d02df9b7a5fe5769bbc7004771af64230b1eff6319',
    'team_details.csv': 'e9096583fe01b3ec0907298e9af703c4cef816f39a6aa211594484d68f84b62c',
    'transfer_history.csv': '5c602e631654e2f25a646d88a47bf7070e386f993103c2605aef91976ed0be65',
    'euro2020_squads.html': '4349955b3a7c6b3e85bd87e8bb03e67133d5e0a3b2e1fe0ef70d98b50e15640f',
}


def source(name):
    if name == 'euro2020_squads.html':
        return 'uefa', 'https://www.uefa.com/uefaeuro/history/news/0269-12464679fb2e-84fa175e53ca-1000--confirmed-euro-2020-squads/'
    if name.endswith('.gz'):
        return 'dcaribou', f'{R2}/{name}'
    large = name in {'player_performances.csv', 'transfer_history.csv'}
    host = 'media.githubusercontent.com/media' if large else 'raw.githubusercontent.com'
    folder = 'player_injuries' if name.startswith('player_injuries') else Path(name).stem
    return 'salimt', f'https://{host}/salimt/football-datasets/{TM_COMMIT}/datalake/transfermarkt/{folder}/{name}'


def digest(file):
    h = hashlib.sha256()
    with file.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def download_tm(directory, cache=None):
    manifest = []
    for name, sha in CHECKSUMS.items():
        owner, url = source(name)
        dest = directory / 'raw' / owner / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.exists():
            with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False) as temp:
                partial = Path(temp.name)
            try:
                cached = cache / name if cache else None
                if cached and cached.exists():
                    shutil.copyfile(cached, partial)
                else:
                    with urlopen(Request(url, headers={'User-Agent': 'FootballResearchData/1.0'}), timeout=120) as response, partial.open('wb') as out:
                        shutil.copyfileobj(response, out)
                if digest(partial) != sha:
                    raise ValueError(f'Inna wersja archiwum: {url}')
                partial.replace(dest)
            finally:
                partial.unlink(missing_ok=True)
        elif digest(dest) != sha:
            raise ValueError(f'Istniejący plik ma inną sumę kontrolną: {dest}')
        manifest.append([owner, name, dest.stat().st_size, sha, url])
    with (directory / 'raw' / 'zrodla.csv').open('w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['source', 'filename', 'bytes', 'sha256', 'url'])
        w.writerows(manifest)
    print(f'Zweryfikowano {len(manifest)} plików w {directory / "raw"}')


# Reconstruct dated senior international appearances from lineups and substitutions.


CUTOFF = '2026-06-30'
SALIMT = 'player_national_performances.csv'
# Federation reports confirm appearances outside the archived tournament coverage.
PROTOCOLS = {
    '912053': ('2008-09-10', {'3442': {'38253'}},
               'https://www.laczynaspilka.pl/biblioteka/mecze/san-marino-polska-02-10092008'),
    '2383372': ('2014-05-13', {'3442': {'67431', '79510'},
                              '3262': {'117674', '146164', '153084', '42783', '49730', '55114',
                                       '57051', '82009', '82097', '86202', '88590'}},
                'https://pzpn.pl/en/national-teams/national-team-a/news/2014-05-13/goalless-draw-with-germany'),
}
FILES = {
    SALIMT: '6eebe909cb0ddca868f510aafaf704d4945311ed10d66204473843fcc74c20a3',
    'national_teams.csv.gz': '24ddf7b5c432143e3b471e0fd5f6a46713914609566403a735674d1a1cf1f939',
    'game_lineups.csv.gz': '5e83d6fad28364aadfea608013700cf09990062eede1ad9ef189189b0af47ba2',
    'game_events.csv.gz': '80eb3b2a85c780b2caaf1e8850c3d16de7f8b1240b53aaf415bdc56b641d7d68',
    **{k: CHECKSUMS[k] for k in ('appearances.csv.gz', 'games.csv.gz', 'players.csv.gz', 'player_profiles.csv')},
}


def records(path):
    opener = gzip.open if path.suffix == '.gz' else open
    with opener(path, 'rt', encoding='utf-8-sig', newline='') as stream:
        yield from csv.DictReader(stream)


def save(path, rows, columns):
    temporary = path.with_name(path.name + '.tmp')
    opener = gzip.open if path.suffix == '.gz' else open
    with opener(temporary, 'wt', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, columns, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def sources(root, cache):
    """Reuse verified source archives where available."""
    folder = root / 'Reprezentacje/raw/transfermarkt'
    folder.mkdir(exist_ok=True, parents=True)
    paths, manifest = {}, []
    for filename, checksum in FILES.items():
        owner, url = source(filename)
        original = root / 'Transfermarkt/raw' / owner / filename
        dest = original if original.exists() else folder / filename
        if not dest.exists():
            with tempfile.NamedTemporaryFile(dir=folder, delete=False) as stream:
                temp = Path(stream.name)
            try:
                if cache and (cache / filename).exists():
                    shutil.copyfile(cache / filename, temp)
                else:
                    with urlopen(Request(url, headers={'User-Agent': 'FootballResearch/1.0'}), timeout=180) as response, temp.open('wb') as f:
                        shutil.copyfileobj(response, f)
                if digest(temp) != checksum:
                    raise ValueError(f'Zmieniona wersja źródła: {filename}')
                temp.replace(dest)
            finally:
                temp.unlink(missing_ok=True)
        if digest(dest) != checksum:
            raise ValueError(f'Nieoczekiwana suma SHA-256: {dest}')
        paths[filename] = dest
        manifest.append(dict(filename=filename, sha256=checksum, size_bytes=dest.stat().st_size, url=url))
    save(folder / 'zrodla.csv', manifest, list(manifest[0]))
    return paths


def download_internationals(root, cache=None):
    src = sources(root, cache)
    out = root / 'Reprezentacje/transfermarkt'
    out.mkdir(exist_ok=True, parents=True)
    names = {x['player_id']: x['name'] for x in records(src['players.csv.gz'])}
    for x in records(src['player_profiles.csv']):
        names.setdefault(x['player_id'], re.sub(r' \(\d+\)$', '', x['player_name']))
    # Distinguish senior and youth teams when checking totals.
    nt = {x['national_team_id']: x['name'] for x in records(src['national_teams.csv.gz']) if x['fifa_ranking'].isdigit()}
    games = {x['game_id']: x for x in records(src['games.csv.gz'])
             if x['competition_type'] == 'national_team_competition' and x['date'] <= CUTOFF}
    scope = {i: {x['home_club_id'], x['away_club_id']} for i, x in games.items()}
    for g in games.values():
        for side in ('home', 'away'):
            nt.setdefault(g[f'{side}_club_id'], g[f'{side}_club_name'])
    appearances, squads, substitutions = {}, [], []
    coverage = defaultdict(Counter)

    def entry(row, team, player):
        key = (row['game_id'], team, player)
        if key not in appearances:
            g = games[row['game_id']]
            appearances[key] = dict(game_id=row['game_id'], date=g['date'], competition=g['competition_id'], team_id=team,
                                     team=nt[team], player_id=player, player=names.get(player, ''), starter='',
                                     minute_in='', minute_out='', minutes_reported='', evidence=set())
        return appearances[key]

    for x in records(src['game_lineups.csv.gz']):
        gid, team, pid = x['game_id'], x['club_id'], x['player_id']
        if team not in scope.get(gid, ()) or not pid:
            continue
        squads.append(x)
        coverage[gid][x['type']] += 1
        if x['type'] == 'starting_lineup':
            z = entry(x, team, pid)
            z['starter'] = 1
            z['player'] = z['player'] or x['player_name']
            z['evidence'].add('wyjściowy skład')
    for x in records(src['appearances.csv.gz']):
        gid, team, pid = x['game_id'], x['player_club_id'], x['player_id']
        if team not in scope.get(gid, ()) or not pid:
            continue
        coverage[gid]['appearance_rows'] += 1
        if x['minutes_played'].isdigit() and int(x['minutes_played']) > 0:
            z = entry(x, team, pid)
            z['minutes_reported'] = x['minutes_played']
            z['player'] = z['player'] or x['player_name']
            z['evidence'].add('dodatnie minuty')
    for x in records(src['game_events.csv.gz']):
        gid, team, pid = x['game_id'], x['club_id'], x['player_id']
        if team not in scope.get(gid, ()):
            continue
        coverage[gid]['event_rows'] += 1
        if x['type'] == 'Substitutions':
            substitutions.append(x)
            for player, field in ((pid, 'minute_out'), (x['player_in_id'], 'minute_in')):
                if player:
                    z = entry(x, team, player)
                    z[field] = x['minute']
                    z['evidence'].add('zmiana')
                    if field == 'minute_in' and z['starter'] == '':
                        z['starter'] = 0
        if x['type'] == 'Goals' and pid and 'own' not in x['description'].lower():
            entry(x, team, pid)['evidence'].add('gol w meczu')
    for x in appearances.values():
        x['evidence'] = ' | '.join(sorted(x['evidence']))
    fields = ['game_id', 'date', 'competition', 'team_id', 'team', 'player_id', 'player', 'starter',
              'minute_in', 'minute_out', 'minutes_reported', 'evidence']
    save(out / 'udokumentowane_wystepy_A.csv.gz', sorted(appearances.values(), key=lambda x: (x['date'], x['game_id'], x['team_id'], x['player_id'])), fields)
    save(out / 'sklady_meczowe_A.csv.gz', squads, list(squads[0]))
    save(out / 'zmiany_A.csv.gz', substitutions, list(substitutions[0]))
    sources_by_game = []
    for gid, g in games.items():
        row = {k: g[k] for k in ('game_id', 'date', 'competition_id', 'home_club_id', 'away_club_id', 'home_club_name', 'away_club_name', 'url')}
        row.update({k: coverage[gid][k] for k in ('starting_lineup', 'substitutes', 'appearance_rows', 'event_rows')})
        sources_by_game.append(row)
    save(out / 'pokrycie_meczow_A.csv.gz', sources_by_game, list(sources_by_game[0]))

    totals = list(records(src[SALIMT]))
    key_counts = Counter((r['player_id'], r['team_id']) for r in totals)
    debut_candidates = defaultdict(set)
    controls = []
    for r in totals:
        pid, tid = r['player_id'], r['team_id']
        mid = re.sub(r'\.0$', '', r['debut_game_id'])
        level = 'senior_A' if tid in nt else 'U21' if tid == '9324' else 'nieustalony'
        controls.append(dict(player_id=pid, player=names.get(pid, ''), team_id=tid, team=nt.get(tid, 'Poland U21' if tid == '9324' else ''),
                             level=level, matches=r['matches'], goals=r['goals'], archive_career_state=r['career_state'],
                             debut_game_id=mid, raw_debut=r['debut'], rows_for_player_team=key_counts[pid, tid]))
        if level == 'senior_A' and r['matches'].isdigit() and int(r['matches']) > 0 and mid:
            debut_candidates[pid, tid].add(mid)
    save(out / 'sumy_kontrolne_wszystkie_kadry.csv.gz', controls, list(controls[0]))
    debuts = []
    for (pid, tid), ids in sorted(debut_candidates.items()):
        gid = next(iter(ids)) if len(ids) == 1 else ''
        compatible = tid in scope.get(gid, ())
        day = games[gid]['date'] if compatible else ''
        status = 'terminarz dcaribou' if day else 'sprzeczne identyfikatory debiutu' if not gid else 'brak daty zgodnego meczu w lokalnym terminarzu'
        on_pitch = (gid, tid, pid) in appearances
        url = games[gid]['url'] if day else ''
        if gid in PROTOCOLS:
            verified_day, players_by_team, federation_url = PROTOCOLS[gid]
            if pid in players_by_team.get(tid, set()):
                day, status, on_pitch, url = verified_day, 'protokół federacji', True, federation_url
        debuts.append(dict(player_id=pid, player=names.get(pid, ''), team_id=tid, team=nt[tid],
                           debut_game_id=' | '.join(sorted(ids)), debut_date=day, status=status,
                           appearance_confirmed=1 if on_pitch else '', match_date_source=url))
    save(out / 'debiuty_A.csv.gz', debuts, list(debuts[0]))
    print(f'{len(games)} meczów, {len(appearances)} udokumentowanych występów, {len(squads)} miejsc w składach, '
          f'{len(substitutions)} zmian. {len(totals)} sum kontrolnych i {sum(bool(x["debut_date"]) for x in debuts)} datowanych debiutów A.')


# Download the dated June EA ratings snapshot.

EA_COMMIT = '5f2f8c65d05019e30dfdc07d5492ac93bab87b21'
REPO = 'jamesmgg/worldcup26'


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


def download_june_ratings(raw):
    meta = json.loads(download(f'https://api.github.com/repos/{REPO}/commits/{EA_COMMIT}'))
    parent = meta['parents'][0]['sha']
    files = [f['filename'] for f in meta['files'] if f['filename'].startswith('src/data/teams/')]
    refs = [(rev, f) for rev in (parent, EA_COMMIT) for f in files]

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
            for rev in (parent, EA_COMMIT):
                z.writestr(f'{rev}/{Path(f).name}', contents[rev, f])
            current = json.loads(contents[EA_COMMIT, f])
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


# Download versioned FIFA and EA archives and record checksums.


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


def download_ratings(directory):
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
        download_june_ratings(raw)
    with zipfile.ZipFile(path) as z:
        rows.append([path.name,path.stat().st_size,sha256(path),len(z.namelist()),EA_COMMIT,
                     f'https://github.com/{REPO}/commit/{EA_COMMIT}', '',
                     'Odczyt katalogu EA 17 czerwca 2026, tylko kadrowicze o udokumentowanej zmianie (812); brak ID EA.'])
    with (directory / 'zrodla.csv').open('w', encoding='utf-8', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['archive', 'bytes', 'sha256', 'files', 'version', 'source', 'download', 'remarks'])
        writer.writerows(rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path('private/data'))
    parser.add_argument('--source', choices=['all', 'statsbomb', 'tm', 'ea'], default='all')
    args = parser.parse_args()
    data = args.data.resolve()
    data.mkdir(parents=True, exist_ok=True)
    if args.source in ('all', 'statsbomb'):
        import subprocess
        script = Path(__file__).with_name('01_statsbomb.R')
        subprocess.run(['Rscript', '--vanilla', script, data/'StatsBomb'], check=True)
    if args.source in ('all', 'tm'):
        download_tm(data/'Transfermarkt')
        download_internationals(data)
    if args.source in ('all', 'ea'):
        download_ratings(data/'FIFA')
