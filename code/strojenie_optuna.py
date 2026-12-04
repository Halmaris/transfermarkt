"""Load model inputs and tune on the chronological validation split."""

from pathlib import Path

import numpy as np
import pandas as pd

from ocena_wycen import bledy


KEYS = ['tm_id', 't']


def zastosuj_maske(x, folder_selekcji, grupa, wariant, etap):
    """Apply the mask estimated for the appropriate training stage."""
    if etap not in ('strojenie', 'koncowy'):
        raise ValueError('Wybierz etap strojenie lub koncowy.')
    mask = pd.read_csv(Path(folder_selekcji)/'maska_cech.csv')
    part = mask.loc[mask['grupa'].eq(grupa) & mask['wariant'].eq(wariant) & mask['etap'].eq(etap)]
    if part.empty or list(part['cecha']) != list(x.columns) or not part['wybrana'].isin([0, 1]).all():
        raise ValueError(f'Maska nie odpowiada kolumnom: {grupa}/{wariant}/{etap}')
    return x.loc[:, part.loc[part['wybrana'].eq(1), 'cecha'].tolist()]


def wczytaj_zbior(folder, grupa, wariant, zbior, sekwencje=False, *, folder_selekcji=None, etap=None):
    """Align predictors, outcomes and optional sequences by player and date."""
    root = Path(folder)
    directory = root/grupa/zbior
    dtypes = pd.read_csv(root/'slownik_cech.csv')
    cats = dtypes.loc[dtypes['type'].eq('category') & dtypes['table'].ne('sekwencja_statsbomb'), 'field']
    # Keep literal league and country codes. Empty fields are missing.
    opts = {'keep_default_na': False, 'na_values': ['']}
    x = pd.read_csv(directory/f'X_{wariant}.csv.gz', dtype=dict.fromkeys(cats, 'string'), **opts).set_index(KEYS, verify_integrity=True)
    for field in x.columns.difference(cats):
        x[field] = pd.to_numeric(x[field], errors='raise').astype('float64')
    target = pd.read_csv(directory/'wynik.csv.gz', **opts).set_index(KEYS, verify_integrity=True)
    if not x.index.equals(target.index):
        raise ValueError('Różna kolejność obserwacji w danych i w wyniku.')
    if folder_selekcji is not None:
        x = zastosuj_maske(x, folder_selekcji, grupa, wariant, etap)
    elif etap is not None:
        raise ValueError('Podano etap bez katalogu masek.')
    seq = None
    if sekwencje:
        if 'statsbomb' not in wariant:
            raise ValueError('Ten wariant nie obejmuje meczów StatsBomb.')
        seq = pd.read_csv(directory/'mecze_statsbomb.csv.gz', **opts).set_index(KEYS)
    return x, target, seq


def stroj(folder, grupa, wariant, prognozuj, *, sekwencje=False, kryterium='mae_log', n_trials=50,
          seed=42, folder_selekcji=None):
    """Choose model parameters on the chronological validation split."""
    import optuna

    opts = dict(folder_selekcji=folder_selekcji, etap='strojenie' if folder_selekcji is not None else None)
    x, train, seq = wczytaj_zbior(folder, grupa, wariant, 'uczacy', sekwencje, **opts)
    xv, val, seqv = wczytaj_zbior(folder, grupa, wariant, 'walidacyjny', sekwencje, **opts)
    if train['h'].max() > min(xv.index.get_level_values('t')):
        raise ValueError('Na pierwszą datę walidacji nie są dostępne wszystkie wyniki uczące.')
    if kryterium not in bledy([1], [1], [0]):
        raise ValueError(f'Nieznane kryterium: {kryterium}')

    def objective(trial):
        y_hat = prognozuj(trial, x, train['y'], xv, seq, seqv)
        if isinstance(y_hat, pd.Series) and not y_hat.index.equals(xv.index):
            raise ValueError('Indeks prognoz różni się od indeksu walidacji.')
        metrics = bledy(val['tm_eur_t'], val['tm_eur_h'], np.asarray(y_hat))
        for name, value in metrics.items():
            trial.set_user_attr(name, value)
        return metrics[kryterium]

    study = optuna.create_study(direction='minimize', sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=n_trials, n_jobs=1)
    return study
