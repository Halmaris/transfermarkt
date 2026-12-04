"""Download the source archives used for the half-year panel."""
import argparse
from pathlib import Path
import subprocess
import sys

code = Path(__file__).resolve().parent / 'code'

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path('private/data'))
    parser.add_argument('--source', choices=['all', 'statsbomb', 'tm', 'ea'], default='all')
    args = parser.parse_args()
    data = args.data.resolve()
    data.mkdir(parents=True, exist_ok=True)
    # Match and event access is authenticated locally by StatsBombR.
    if args.source in ('all', 'statsbomb'):
        subprocess.run(['Rscript', '--vanilla', code/'pobierz_statsbomb.R', data/'StatsBomb'], check=True)
    if args.source in ('all', 'tm'):
        for script, folder in [('pobierz_transfermarkt.py', data/'Transfermarkt'),
                               ('pobierz_reprezentacje_tm.py', data)]:
            subprocess.run([sys.executable, code/script, '--katalog', folder], check=True)
    if args.source in ('all', 'ea'):
        subprocess.run([sys.executable, code/'pobierz_fifa.py', '--katalog', data/'FIFA'], check=True)
