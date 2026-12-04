"""Fit and compare the baseline candidate models by role and input set."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import fcntl
import hashlib
import itertools
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
import optuna
import pandas as pd

from ocena_wycen import bledy
from strojenie_optuna import wczytaj_zbior

ROLE = ('bramka', 'pole')
WARIANTY = ('tm', 'tm_fifa', 'tm_statsbomb', 'tm_fifa_statsbomb')
METODY = ('gam', 'catboost', 'rf', 'mlp', 'mlp_gru')


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def jeden(models, out, grupa, wariant, metoda, wejscie, n_trials, seed):
    """Refit the validation-selected specification and save paired test predictions."""
    folder = models/'zbiory'
    seq = metoda == 'mlp_gru'
    katalog = out/grupa/wariant/metoda/wejscie
    katalog.mkdir(parents=True, exist_ok=True)
    with (katalog/'blokada').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        model_code = 'siec_wyceny' if metoda.startswith('mlp') else 'modele_drzewa_gam'
        import importlib
        alg = importlib.import_module(model_code)
        source = Path(__file__).parent
        files = [source/(model_code+'.py'), Path(__file__), source/'strojenie_optuna.py',
                 source/'ocena_wycen.py', folder/'slownik_cech.csv']
        part = ['uczacy', 'walidacyjny', 'testowy']
        datafiles = [f'X_{wariant}.csv.gz', 'wynik.csv.gz']
        if seq:
            datafiles.append('mecze_statsbomb.csv.gz')
        files += [folder/grupa/s/n for s in part for n in datafiles]
        mask = models/'selekcja_lasso' if wejscie == 'lasso' else None
        if mask is not None:
            files.append(mask/'maska_cech.csv')
        stamp = {'sha256': [sha(f) for f in files], 'n_trials': n_trials, 'seed': seed}
        marker = katalog/'gotowe.json'
        if marker.exists():
            if json.loads(marker.read_text()) != stamp:
                raise RuntimeError(f'Zmienione dane lub ustawienia w {katalog}. Wskaż nowy katalog przebiegu.')
            return str(katalog)

        def load(s, stage):
            return wczytaj_zbior(folder, grupa, wariant, s, seq,
                                 folder_selekcji=mask, etap=stage if mask else None)

        x, train, mecze = load('uczacy', 'strojenie')
        xv, val, meczev = load('walidacyjny', 'strojenie')
        if train.h.max() > min(xv.index.get_level_values('t')):
            raise ValueError('Docelowe wyceny uczące nie są znane przed walidacją.')

        def predict(params, a, y, b, sa, sb):
            pred = np.asarray(alg.dopasuj(metoda, params, a, y, b, seed=seed, mecze=sa, mecze_eval=sb))
            if pred.shape != (len(b),) or not np.isfinite(pred).all():
                raise ValueError(f'Błędny kształt lub wartości prognoz {metoda}.')
            return pred

        def objective(trial):
            params = alg.zaproponuj(metoda, trial)
            preds = predict(params, x, train.y, xv, mecze, meczev)
            return float(np.mean(np.abs(val.y.to_numpy()-preds)))

        optuna.logging.set_verbosity(optuna.logging.WARNING)
        sampler = optuna.samplers.TPESampler(seed=seed, n_startup_trials=4)
        study = optuna.create_study(direction='minimize', sampler=sampler)
        study.optimize(objective, n_trials=n_trials, n_jobs=1)
        best = alg.zaproponuj(metoda, optuna.trial.FixedTrial(study.best_params))
        if mask:
            x, train, mecze = load('uczacy', 'koncowy')
            xv, val, meczev = load('walidacyjny', 'koncowy')
        xt, test, seqtest = load('testowy', 'koncowy')
        if val.h.max() > min(xt.index.get_level_values('t')):
            raise ValueError('Docelowe wyceny walidacyjne nie są znane przed testem.')
        pooled = pd.concat([x, xv], verify_integrity=True)
        labels = pd.concat([train.y, val.y], verify_integrity=True)
        pooled_seq = pd.concat([mecze, meczev]) if seq else None
        preds = predict(best, pooled, labels, xt, pooled_seq, seqtest)
        scores = []
        for name, take in [('wszystkie', np.ones(len(test), dtype=bool)),
                           ('nowa_wycena_TM', test.tm_wpis_w_polroczu_h.eq(1).to_numpy())]:
            cell = test.loc[take]
            scores.append(dict(proba=name, n=len(cell), **bledy(cell.tm_eur_t, cell.tm_eur_h, preds[take])))
        with TemporaryDirectory(dir=katalog) as tmp:
            stage = Path(tmp)
            forecasts = test[['h','tm_eur_t','tm_eur_h','y','tm_wpis_w_polroczu_h']].copy()
            forecasts['y_hat'] = preds
            forecasts['eur_hat'] = test.tm_eur_t * np.exp(preds)
            forecasts.to_csv(stage/'prognozy_test.csv.gz')
            pd.DataFrame(scores).to_csv(stage/'metryki.csv', index=False)
            study.trials_dataframe().to_csv(stage/'proby_optuna.csv', index=False)
            (stage/'parametry.json').write_text(json.dumps(dict(wybrane=best, mae_log_walidacja=study.best_value,
                indeks_proby=study.best_trial.number), ensure_ascii=False, indent=2))
            for file in stage.iterdir():
                file.replace(katalog/file.name)
            pending = stage/'gotowe.json'
            pending.write_text(json.dumps(stamp, indent=2))
            pending.replace(marker)
        return str(katalog)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--modele', type=Path, default=Path.home()/'DaneSportowe/WycenaPilkarzy/Modele')
    p.add_argument('--out', type=Path)
    p.add_argument('--wejscie', choices=['pelne','lasso','oba'], default='oba')
    p.add_argument('--proby', type=int, default=12)
    p.add_argument('--procesy', type=int, default=3)
    p.add_argument('--seed', type=int, default=42)
    args = p.parse_args()
    if args.proby < 1 or args.procesy < 1:
        p.error('Liczby prób i procesów muszą być dodatnie.')
    out = args.out or args.modele/'porownanie'
    inputs = ('pelne','lasso') if args.wejscie == 'oba' else (args.wejscie,)
    jobs = [(g,v,m,i) for i,g,v,m in itertools.product(inputs,ROLE,WARIANTY,METODY)
            if m != 'mlp_gru' or 'statsbomb' in v]
    print(f'{len(jobs)} konfiguracji × {args.proby} prób Optuny. Wyniki w {out}.', flush=True)
    with ProcessPoolExecutor(args.procesy) as pool:
        futures = {pool.submit(jeden, args.modele, out, *job, args.proby, args.seed):job for job in jobs}
        failed = []
        for future in as_completed(futures):
            job = futures[future]
            try:
                name = future.result()
                print(f'OK {name}', flush=True)
            except Exception as e:
                import traceback
                print(f'BŁĄD {job}\n{traceback.format_exc()}', file=sys.stderr, flush=True)
                failed.append(job)
        if failed:
            raise RuntimeError(f'Nieukończone konfiguracje: {failed}')


if __name__ == '__main__':
    main()
