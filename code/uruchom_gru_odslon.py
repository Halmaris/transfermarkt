"""Fit readership GRUs for the four source sets and two roles."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import fcntl
from itertools import product
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import optuna
import pandas as pd

from ocena_wycen import bledy
from siec_gru_odslon import dopasuj, parametry, przygotuj, wczytaj_dni
from strojenie_optuna import wczytaj_zbior
from uruchom_modele import ROLE, WARIANTY, sha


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


def jeden(models, out, role, variant, regime, trials, seed):
    tab = models/'zbiory'
    has_matches = 'statsbomb' in variant
    dest = out/role/variant/metoda(variant)/regime
    dest.mkdir(parents=True,exist_ok=True)
    mask = models/'selekcja_lasso' if regime == 'lasso' else None
    with (dest/'blokada').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        code = Path(__file__).resolve().parent
        paths = [code/name for name in ('siec_gru_odslon.py','uruchom_gru_odslon.py','siec_wyceny.py','strojenie_optuna.py','ocena_wycen.py','uruchom_modele.py')]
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--modele',type=Path,required=True)
    parser.add_argument('--out',type=Path)
    parser.add_argument('--proby',type=int,default=100)
    parser.add_argument('--procesy',type=int,default=1)
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--grupa',choices=ROLE)
    parser.add_argument('--wariant',choices=WARIANTY)
    parser.add_argument('--wejscie',choices=('pelne','lasso','oba'),default='oba')
    p=parser.parse_args()
    if p.proby < 1 or p.procesy < 1:
        parser.error('Liczba prób i procesów musi być dodatnia')
    out=p.out or p.modele/'porownanie_gru_odslon'
    jobs=list(product((p.grupa,) if p.grupa else ROLE,(p.wariant,) if p.wariant else WARIANTY,
                      ('pelne','lasso') if p.wejscie=='oba' else (p.wejscie,)))
    with ProcessPoolExecutor(max_workers=p.procesy) as pool:
        workers=[pool.submit(jeden,p.modele,out,role,v,r,p.proby,p.seed) for role,v,r in jobs]
        for future in as_completed(workers):
            print('OK',future.result(),flush=True)


if __name__=='__main__':
    main()
