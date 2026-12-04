"""Reconstruct dated senior international appearances from lineups and substitutions."""
import argparse
import csv
import gzip
import re
import shutil
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from urllib.request import Request, urlopen

from pobierz_transfermarkt import CHECKSUMS, digest, source

ROOT = Path(__file__).resolve().parents[1] / 'private/data'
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


def main(root, cache=None):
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


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--katalog', type=Path, default=ROOT)
    parser.add_argument('--kopie', type=Path, help='Katalog już pobranych archiwów o wskazanych sumach SHA-256')
    args = parser.parse_args()
    main(args.katalog, args.kopie)
