"""Build the four input matrices and score persistence on the common cohort."""

import argparse
import csv
import subprocess
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from panel_polroczny import BASE
from zbiory_modeli import KEY, ROLES, SPLITS, VARIANTS


def sprawdz_zapis(out, total):
    data = out/'zbiory'
    dictionary = pd.read_csv(data/'slownik_cech.csv')
    metrics = pd.read_csv(out/'bledy_modelu_bazowego.csv').query("proba == 'wszystkie'")
    unique = set()
    for role, name in ROLES.items():
        allowed = dictionary[dictionary['group'].isin(['wspolne', role])]
        for part, part_name in SPLITS.items():
            directory = data/role/part
            y = pd.read_csv(directory/'wynik.csv.gz').set_index(KEY, verify_integrity=True)
            if unique.intersection(y.index):
                raise ValueError('Klucz występuje w kilku zbiorach lub w obu grupach pozycji.')
            unique.update(y.index)
            log_ratio = np.log(y['tm_eur_h']/y['tm_eur_t'])
            if not np.allclose(log_ratio, y['y'], rtol=1e-12, atol=1e-12):
                raise ValueError('Zapisana zmienna zależna różni się od logarytmu ilorazu wycen.')
            baseline = metrics[metrics.grupa.eq(name) & metrics.zbior.eq(part_name)].iloc[0]
            loss = (y['tm_eur_h'] - y['tm_eur_t']).abs()
            if len(y) != baseline['n'] or not np.allclose([loss.mean(), 100*(loss/y['tm_eur_h']).mean(), np.sqrt((loss**2).mean())],
                                                         baseline[['mae_eur', 'mape_proc', 'rmse_eur']].to_numpy(float)):
                raise ValueError('Błędy bazowe nie zgadzają się z zapisanymi wartościami w euro.')
            for variant, src in VARIANTS.items():
                # Check the actual headers and row keys read by the estimators.
                file = directory/f'X_{variant}.csv.gz'
                fields = list(pd.read_csv(file, nrows=0).columns)
                expected = allowed.loc[allowed['table'].isin(src), 'field'].tolist()
                ids = pd.read_csv(file, usecols=KEY).set_index(KEY, verify_integrity=True)
                if fields != KEY+expected or not ids.index.equals(y.index):
                    raise ValueError(f'Niezgodność kluczy lub wariantu źródeł w {file}')
            matches = pd.read_csv(directory/'mecze_statsbomb.csv.gz', usecols=KEY+['match_id', 'match_date'])
            if (matches.duplicated(KEY+['match_id']).any() or (matches.match_date > matches.t).any()
                    or set(matches.set_index(KEY).index.unique()) != set(y.index)):
                raise ValueError('Niepoprawne klucze lub daty sekwencji w pliku wynikowym.')
    if len(unique) != total:
        raise ValueError('Zapisane zbiory obejmują inną liczbę kluczy niż panel.')


def podsumowanie(out, proba):
    panel = pd.read_csv(proba/'panel_polroczny.csv.gz', usecols=['tm_id', 'status', 'tm_wpis_w_polroczu_h'])
    included = panel.loc[panel.status.eq('włączony')]
    coverage = pd.read_csv(proba/'statsbomb_pokrycie_wystepow.csv')
    metrics = pd.read_csv(out/'bledy_modelu_bazowego.csv')
    main = metrics.loc[metrics.proba.eq('wszystkie')].set_index(['zbior', 'grupa'])
    def liczba(x, decimals=0):
        return f'{x:,.{decimals}f}'.replace(',', ' ').replace('.', ',')
    report = ['# Błąd prognozy bez zmiany wyceny', '',
              f'Obliczenie z dnia {date.today():%d.%m.%Y} obejmuje {liczba(coverage.found_matches.sum())} meczów '
              f'w {int(coverage.found_matches.gt(0).sum())} ligosezonach. Do wspólnej próby zakwalifikowano {liczba(len(included))} '
              f'par zawodnik–półrocze u {liczba(included.tm_id.nunique())} zawodników.', '',
              'Prognoza przypisuje zawodnikowi obecną wycenę na koniec następnego półrocza. '
              'Każda para zawodnik–półrocze ma jednakową wagę. MAPE jest liczone względem dodatniej kwoty końcowej.', '',
              '| Zbiór | Grupa | Obserwacje | MAE [EUR] | MAPE [%] | RMSE [EUR] |',
              '|---|---|---:|---:|---:|---:|']
    for split in SPLITS.values():
        for role in ROLES.values():
            r = main.loc[split, role]
            report.append(f'| {split} | {role} | {liczba(r.n)} | {liczba(r.mae_eur)} | '
                          f'{liczba(r.mape_proc, 2)} | {liczba(r.rmse_eur)} |')
    carried = int(included.tm_wpis_w_polroczu_h.eq(0).sum())
    report.extend(['', f'Dla {liczba(carried)} obserwacji końcowa kwota pochodzi z wcześniejszego półrocza '
                   'z powodu braku nowej dodatniej wyceny w archiwum. W takich wierszach błąd prognozy bazowej jest zerowy.', '',
                   'Plik `bledy_modelu_bazowego.csv` zawiera niezaokrąglone MAE i RMSE w EUR oraz osobny wynik '
                   'dla wierszy ze świeżą wyceną końcową. Plik `zbiory/liczebnosci.csv` zawiera liczebności '
                   'poszczególnych wariantów i liczbę predyktorów. Definicje miar opisano w `OPIS.md`.'])
    path = out/'WYNIKI_BAZOWE.md'
    temp = path.with_suffix('.tmp')
    temp.write_text('\n'.join(report)+'\n', encoding='utf-8')
    temp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=BASE)
    parser.add_argument('--proba', type=Path, help='Domyślnie Proba/po_pobraniu.')
    parser.add_argument('--out', type=Path, help='Domyślnie Modele.')
    args = parser.parse_args()
    proba = args.proba or args.root/'Proba/po_pobraniu'
    out = args.out or args.root/'Modele'
    panel = proba/'panel_polroczny.csv.gz'
    with (proba/'liczebnosci_zbiorow.csv').open() as file:
        total = next(int(r['obserwacje_zawodnik_polrocze']) for r in csv.DictReader(file)
                     if r['zbior'] == 'łącznie' and r['grupa'] == 'łącznie')
    if total == 0:
        raise ValueError('Pusta próba do modelowania.')
    scripts = Path(__file__).resolve().parent
    subprocess.run([sys.executable, scripts/'ocena_wycen.py', '--panel', panel,
                    '--wynik', out/'bledy_modelu_bazowego.csv'], check=True)
    for name in ['cechy_tm_modelu.py', 'cechy_fifa_modelu.py', 'cechy_zdarzen_modelu.py']:
        subprocess.run([sys.executable, scripts/name, '--root', args.root, '--proba', proba,
                        '--out', out/'cechy'], check=True)
    subprocess.run([sys.executable, scripts/'zbiory_modeli.py', '--panel', panel,
                    '--cechy', out/'cechy', '--out', out/'zbiory'], check=True)
    with (out/'zbiory/liczebnosci.csv').open() as file:
        counts = list(csv.DictReader(file))
    if len(counts) != 24 or any(sum(int(r['obserwacje']) for r in counts if r['wariant'] == variant) != total
                                for variant in {r['wariant'] for r in counts}):
        raise ValueError('Liczebności wariantów różnią się od zweryfikowanego panelu.')
    sprawdz_zapis(out, total)
    podsumowanie(out, proba)
    print(f'Zweryfikowano 24 zestawy cech dla {total} par zawodnik–półrocze.', flush=True)


if __name__ == '__main__':
    main()
