"""Score forecasts on the original euro scale and compare them with persistence."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from panel_polroczny import BASE


def bledy(v_t, v_h, y_hat):
    """Weight each player date equally and divide percentage error by endpoint value."""
    v_t, v_h, y_hat = [np.asarray(x, dtype='float64') for x in (v_t, v_h, y_hat)]
    if v_t.ndim != 1 or not len(v_t) or not (v_t.shape == v_h.shape == y_hat.shape):
        raise ValueError('Oczekiwano niepustych wektorów równej długości.')
    if np.any(v_t <= 0) or np.any(v_h <= 0) or not all(np.isfinite(x).all() for x in (v_t, v_h, y_hat)):
        raise ValueError('Metryki panelu wymagają dodatnich kwot i skończonych prognoz.')
    with np.errstate(over='raise', invalid='raise'):
        blad_eur = v_t * np.exp(y_hat) - v_h
        blad_pp = 100 * blad_eur / v_t
        blad_log = y_hat - np.log(v_h / v_t)
        return {
            'mae_eur': float(np.abs(blad_eur).mean()),
            'mape_proc': float(100 * (np.abs(blad_eur) / v_h).mean()),
            'rmse_eur': float(np.sqrt(np.square(blad_eur).mean())),
            'mae_zmiany_pp': float(np.abs(blad_pp).mean()),
            'rmse_zmiany_pp': float(np.sqrt(np.square(blad_pp).mean())),
            'mae_log': float(np.abs(blad_log).mean()),
            'rmse_log': float(np.sqrt(np.square(blad_log).mean())),
        }


def porownaj_kopie(panel):
    """Carry the current value forward for every test observation."""
    df = pd.read_csv(panel, usecols=['tm_id', 't', 'zbior', 'grupa', 'status', 'tm_eur_t',
                                    'tm_eur_h', 'tm_wpis_w_polroczu_h'])
    df = df.loc[df['status'].eq('włączony')]
    if df.duplicated(['tm_id', 't']).any():
        raise ValueError('Powtórzone pary zawodnik–data.')
    result = []
    for (split, role), part in df.groupby(['zbior', 'grupa'], sort=False):
        cohorts = {'wszystkie': part, 'nowa_wycena_TM': part[part['tm_wpis_w_polroczu_h'].eq(1)]}
        for label, cohort in cohorts.items():
            summary = dict(zbior=split, grupa=role, proba=label, n=len(cohort),
                           n_zawodnikow=cohort['tm_id'].nunique())
            if len(cohort):
                summary.update(bledy(cohort['tm_eur_t'], cohort['tm_eur_h'], np.zeros(len(cohort))))
            result.append(summary)
    return pd.DataFrame(result)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--panel', type=Path, default=BASE/'Proba/po_pobraniu/panel_polroczny.csv.gz')
    parser.add_argument('--wynik', type=Path, default=BASE/'Modele/bledy_modelu_bazowego.csv')
    args = parser.parse_args()
    result = porownaj_kopie(args.panel)
    args.wynik.parent.mkdir(parents=True, exist_ok=True)
    temp = args.wynik.with_suffix('.tmp')
    result.to_csv(temp, index=False)
    temp.replace(args.wynik)
    print(result.loc[result['proba'].eq('wszystkie')].to_string(index=False))
