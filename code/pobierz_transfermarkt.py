"""Download the study archives of valuations, injuries and club memberships."""
import argparse
import csv
import hashlib
import shutil
import tempfile
from pathlib import Path
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1] / 'private/data' / 'Transfermarkt'
COMMIT = 'da9227e1f42baf74561324290dbf1ad2e3c00edd'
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
    return 'salimt', f'https://{host}/salimt/football-datasets/{COMMIT}/datalake/transfermarkt/{folder}/{name}'


def digest(file):
    h = hashlib.sha256()
    with file.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--katalog', type=Path, default=ROOT)
    parser.add_argument('--kopie', type=Path, help='Opcjonalny katalog wcześniej pobranych plików')
    args = parser.parse_args()
    manifest = []
    for name, sha in CHECKSUMS.items():
        owner, url = source(name)
        dest = args.katalog / 'raw' / owner / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.exists():
            with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False) as temp:
                partial = Path(temp.name)
            try:
                cached = args.kopie / name if args.kopie else None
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
    with (args.katalog / 'raw' / 'zrodla.csv').open('w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['source', 'filename', 'bytes', 'sha256', 'url'])
        w.writerows(manifest)
    print(f'Zweryfikowano {len(manifest)} plików w {args.katalog / "raw"}')


if __name__ == '__main__':
    main()
