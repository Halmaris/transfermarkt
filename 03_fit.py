"""Fit the six-month candidates, select models on validation and score the held-out predictions."""

import argparse
import fcntl
import hashlib
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import product
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import optuna
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent / 'code'))

from evaluation import CASE, KEY, NEW, ROLES, SOURCES
from model_inputs import select_masks, wczytaj_zbior
from networks import fit_readership as dopasuj, parametry, przygotuj, wczytaj_dni
from panel import bledy
from study_files import input_file


# Fit and compare the baseline candidate models by role and input set.


ROLE = ('bramka', 'pole')
WARIANTY = ('tm', 'tm_fifa', 'tm_statsbomb', 'tm_fifa_statsbomb')
METODY = ('gam', 'catboost', 'rf', 'mlp', 'mlp_gru')


def sha(path):
    with input_file(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def fit_candidate(models, out, grupa, wariant, metoda, wejscie, n_trials, seed):
    """Refit the validation-selected specification and save paired test predictions."""
    folder = models/'zbiory'
    seq = metoda == 'mlp_gru'
    katalog = out/grupa/wariant/metoda/wejscie
    katalog.mkdir(parents=True, exist_ok=True)
    with (katalog/'blokada').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if metoda.startswith('mlp'):
            import networks as alg
        else:
            import tabular_models as alg
        code = Path(__file__).resolve().parent / 'code'
        files = [Path(alg.__file__), Path(__file__), code/'model_inputs.py', code/'panel.py', folder/'slownik_cech.csv']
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


# Fit readership GRUs for the four source sets and two roles.


def metoda(wariant):
    return 'mlp_gru_mecze_odslony' if 'statsbomb' in wariant else 'mlp_gru_odslony'


def tune(n_trials, seed, has_matches, checkpoint, objective):
    """Resume the TPE sequence from completed trials."""
    prev = json.loads(checkpoint.read_text()) if checkpoint.exists() else []
    if len(prev) > n_trials:
        raise ValueError('Zapisano więcej prób niż zamówiono')
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction='minimize', sampler=optuna.samplers.TPESampler(seed=seed,n_startup_trials=4))
    for i in range(n_trials):
        trial = study.ask()
        p = parametry(trial,has_matches)
        if i < len(prev):
            if p != prev[i]['params']:
                raise ValueError(f'Niezgodna rekonstrukcja propozycji Optuny w próbie {i}')
            value = prev[i]['value']
        else:
            value = float(objective(p))
            if not np.isfinite(value):
                raise ValueError(f'Nieskończony walidacyjny MAE w próbie {i}')
            prev.append({'params':p, 'value':value})
            tmp = checkpoint.with_suffix('.tmp')
            tmp.write_text(json.dumps(prev))
            tmp.replace(checkpoint)
        study.tell(trial,value)
    return study


def fit_readership_candidate(models, out, role, variant, regime, trials, seed):
    tab = models/'zbiory'
    has_matches = 'statsbomb' in variant
    dest = out/role/variant/metoda(variant)/regime
    dest.mkdir(parents=True,exist_ok=True)
    mask = models/'selekcja_lasso' if regime == 'lasso' else None
    with (dest/'blokada').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        code = Path(__file__).resolve().parent / 'code'
        paths = [Path(__file__), code/'networks.py', code/'model_inputs.py', code/'panel.py']
        paths.append(tab/'slownik_cech.csv')
        names = [f'X_{variant}.csv.gz','wynik.csv.gz','odslony_dzienne.npz'] + (['mecze_statsbomb.csv.gz'] if has_matches else [])
        paths += [tab/role/s/name for s,name in product(('uczacy','walidacyjny','testowy'),names)]
        if mask:
            paths.append(mask/'maska_cech.csv')
        stamp = dict(seed=seed,n_trials=trials,sha256=[sha(f) for f in paths],metoda=metoda(variant),
                     optuna_version=optuna.__version__)
        ready = dest/'gotowe.json'
        inputs = dest/'wejscie.json'
        for f in [ready,inputs]:
            if f.exists() and json.loads(f.read_text()) != stamp:
                raise ValueError(f'Zmienione wejścia lub kod, użyj nowego katalogu wyników: {dest}')
        if ready.exists():
            return str(dest)
        if not inputs.exists():
            temp = inputs.with_suffix('.tmp')
            temp.write_text(json.dumps(stamp,indent=2))
            temp.replace(inputs)

        def load(split,stage):
            x,y,m = wczytaj_zbior(tab,role,variant,split,has_matches,folder_selekcji=mask,etap=stage if mask else None)
            v = wczytaj_dni(tab/role/split/'odslony_dzienne.npz',x.index)
            return x,y,m,v

        x,y,m,v = load('uczacy','strojenie')
        xv,yv,mv,vv = load('walidacyjny','strojenie')
        if y.h.max() > xv.index.get_level_values('t').min():
            raise ValueError('Etykieta treningowa po początku walidacji')
        a,b,sizes = przygotuj(x,xv,v,vv,m,mv)

        def objective(p):
            pred = dopasuj(a,y.y,b,sizes,p,seed)
            return np.mean(np.abs(yv.y.to_numpy()-pred))

        study = tune(trials,seed,has_matches,dest/'optuna_wznowienie.json',objective)
        chosen = study.best_params
        if mask:
            x,y,m,v = load('uczacy','koncowy')
            xv,yv,mv,vv = load('walidacyjny','koncowy')
        xt,yt,mt,vt = load('testowy','koncowy')
        if yv.h.max() > xt.index.get_level_values('t').min():
            raise ValueError('Etykieta walidacyjna po początku testu')
        train = pd.concat([x,xv],verify_integrity=True)
        pooled = pd.concat([y,yv],verify_integrity=True)
        seq = pd.concat([m,mv]) if has_matches else None
        a,b,sizes = przygotuj(train,xt,np.concatenate([v,vv]),vt,seq,mt)
        pred = dopasuj(a,pooled.y,b,sizes,chosen,seed)
        scores = []
        for sample,keep in [('wszystkie',np.ones(len(yt),dtype=bool)),('nowa_wycena_TM',yt.tm_wpis_w_polroczu_h.eq(1).to_numpy())]:
            s=yt.loc[keep]
            scores.append(dict(proba=sample,n=len(s),**bledy(s.tm_eur_t,s.tm_eur_h,pred[keep])))
        forecasts = yt[['h','tm_eur_t','tm_eur_h','y','tm_wpis_w_polroczu_h']].copy()
        forecasts['y_hat'] = pred
        forecasts['eur_hat'] = yt.tm_eur_t * np.exp(pred)
        with TemporaryDirectory(dir=dest) as tmp:
            stage = Path(tmp)
            forecasts.to_csv(stage/'prognozy_test.csv.gz')
            pd.DataFrame(scores).to_csv(stage/'metryki.csv',index=False)
            study.trials_dataframe().to_csv(stage/'proby_optuna.csv',index=False)
            (stage/'parametry.json').write_text(json.dumps(dict(wybrane=chosen,mae_log_walidacja=study.best_value,
                                                                indeks_proby=study.best_trial.number),indent=2))
            for f in stage.iterdir():
                f.replace(dest/f.name)
            (stage/ready.name).write_text(json.dumps(stamp,indent=2))
            (stage/ready.name).replace(ready)
    return str(dest)


def fit(inputs, root, workers, demo=False):
    trials = 2 if demo else 100
    exp = root/NEW
    work = exp/CASE
    for folder in (work/'zbiory', exp/'dane'/CASE/'zbiory'):
        folder.parent.mkdir(parents=True, exist_ok=True)
        if not folder.is_symlink():
            folder.symlink_to(os.path.relpath(inputs, folder.parent), target_is_directory=True)
        if folder.resolve(strict=True) != inputs:
            raise ValueError(f'Input directory differs from the previous run: {folder}')
    select_masks(inputs, work/'selekcja_lasso', n_trials=10 if demo else 100, seed=42)
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context('spawn')) as pool:
        fits = []
        for role, source, regime in product(ROLE, WARIANTY, ('pelne', 'lasso')):
            for method in METODY:
                if method != 'mlp_gru' or 'statsbomb' in source:
                    fits.append(pool.submit(fit_candidate, work, work/'porownanie', role, source,
                                            method, regime, trials, 42))
            fits.append(pool.submit(fit_readership_candidate, work, work/'porownanie_gru_odslon',
                                    role, source, regime, trials, 42))
        for completed in as_completed(fits):
            print(completed.result(), flush=True)
    # Only validation losses enter the regime choice for the distributional networks.
    rows = []
    for directory in sorted(work.glob('porownanie*/[pb]*/*/*/*')):
        path = input_file(directory/'parametry.json')
        if not path.is_file():
            continue
        role, source, method, mask = directory.parts[-4:]
        params = json.loads(path.read_text())
        rows.append(dict(grupa=role, wariant=source, metoda=method, wejscie=mask,
                         badanie=CASE, proba='wszystkie', scenariusz='uzupelnione',
                         mae_log_walidacja=params['mae_log_walidacja'], indeks_proby=params['indeks_proby']))
    if len(rows) != 88:
        raise ValueError(f'Expected 88 original six-month fits, found {len(rows)}')
    register = exp/'porownanie_440'
    register.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(register/'metryki.csv', index=False)
    from mixtures import fit_recurrent_mixture, fit_tabular_mixture, jobs
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context('spawn')) as pool:
        fits = [pool.submit(fit_tabular_mixture, root, role, source, trials)
                for role, source in product(ROLES, SOURCES)]
        fits.extend(pool.submit(fit_recurrent_mixture, root, *job, trials) for job in jobs())
        for completed in as_completed(fits):
            completed.result()


def score(root, out, demo=False):
    from evaluation import comparison
    panels = {}
    for role in ROLES:
        folder = root/NEW/'dane'/CASE/'zbiory'/role
        panels[CASE, role] = {s: pd.read_csv(input_file(folder/s/'wynik.csv.gz'), float_precision='round_trip')
                              .set_index(KEY, verify_integrity=True).sort_index() for s in ('walidacyjny', 'testowy')}
    catalog, scores, contrasts, entry, dated = comparison(root, panels, trials=2 if demo else 100)
    pairs = [(r, label, *values) for r, group in contrasts.items() for label, values in group.items()]
    limits = pd.DataFrame(pairs, columns=['role', 'contrast', 'estimate_EUR', 'lower_EUR', 'upper_EUR'])
    out.mkdir(parents=True, exist_ok=True)
    for name, df in [('primary-validation', catalog), ('primary-scores', scores), ('source-contrasts', limits),
                     ('source-by-entry', entry), ('source-entry-by-origin', dated)]:
        df.to_csv(out/f'{name}.csv', index=False)
    print(f'{len(catalog)} validation candidates scored. Tables written to {out}.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--demo', action='store_true', help='Short run on the bundled synthetic panel only.')
    parser.add_argument('--inputs', type=Path, default=Path('private/prepared'))
    parser.add_argument('--run', type=Path, default=Path('private/refit'))
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--score-only', action='store_true', help='Reuse fits in --run.')
    parser.add_argument('--out', type=Path, default=Path('results/refit'))
    args = parser.parse_args()
    if args.demo:
        args.inputs = Path('results/demo/prepared')
        args.run = Path('results/demo/fits')
        args.out = Path('results/demo/scores')
    if args.workers < 1:
        parser.error('Use at least one worker.')
    if not args.score_only:
        if not input_file(args.inputs/'slownik_cech.csv').is_file():
            parser.error('Run 02_prepare.py or supply the frozen matrix directory with --inputs.')
        # The archived study is read through --score-only. New fits have their own directory.
        if (args.run/NEW/'dane/panel_cech.csv.gz').exists():
            parser.error('Choose a separate directory for the new fits.')
        fit(args.inputs.resolve(), args.run.resolve(), args.workers, args.demo)
    score(args.run.resolve(), args.out, args.demo)
