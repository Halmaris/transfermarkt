"""Fit the match and readership GRU branches with the three-direction mixture head."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys
import time

from direction_model import CASE, NEW, N_TRIALS, ROLES, SEED, SOURCES, fit, reference, read_json
import numpy as np
import optuna
import pandas as pd
import torch

STUDY='Eksperyment_kierunek_GRU_100'
BRANCHES=('both','views','matches')


def jobs():
    # Longest studies start first; match sequences are supplied only in SB bundles.
    return [(role,src,branch) for role in ROLES for branch in BRANCHES for src in reversed(SOURCES)
            if branch=='views' or 'statsbomb' in src]


def prepare(root,role,source,branch,final,regime):
    from siec_wyceny import _liczbowe,_mecze,_tabela
    from siec_gru_odslon import Dane,przygotuj,wczytaj_dni
    from strojenie_optuna import wczytaj_zbior
    exp=root/NEW
    folder=exp/'dane'/CASE/'zbiory'
    want_matches=branch!='views'
    want_views=branch!='matches'
    stage='koncowy' if final else 'strojenie'
    mask=exp/CASE/'selekcja_lasso' if regime=='lasso' else None
    splits=['uczacy','walidacyjny','testowy'] if final else ['uczacy','walidacyjny']
    frames=[];targets=[];matches=[];views=[]
    for split in splits:
        x,y,m=wczytaj_zbior(folder,role,source,split,want_matches,folder_selekcji=mask,etap=stage if mask else None)
        assert x.index.is_unique and x.index.equals(y.index)
        np.testing.assert_allclose(y.y,np.log(y.tm_eur_h/y.tm_eur_t),atol=1e-10)
        frames.append(x);targets.append(y)
        if want_matches:matches.append(m)
        if want_views:views.append(wczytaj_dni(folder/role/split/'odslony_dzienne.npz',x.index))
    xt,yt=frames.pop(),targets.pop()
    x,y=pd.concat(frames),pd.concat(targets)
    assert x.index.is_unique and set(x.index).isdisjoint(xt.index) and y.h.max()<=xt.index.get_level_values('t').min()
    m=mt=None
    if want_matches:
        mt=matches.pop();m=pd.concat(matches)
    if want_views:
        vt=views.pop()
        a,b,sizes=przygotuj(x,xt,np.concatenate(views),vt,m,mt)
    else:
        tab,test,sizes=_tabela(x,xt)
        u,start,count=_mecze(m,x.index)
        v,ts,tc=_mecze(mt,xt.index)
        assert u.columns.equals(v.columns)
        aa,bb=_liczbowe(u,v)
        a,b=Dane(tab,(aa,start,count),None),Dane(test,(bb,ts,tc),None)
    return a,b,sizes,y.y,yt


def worker(root,role,source,branch):
    exp=root/NEW
    sys.path.insert(0,str(Path(__file__).resolve().parent))
    from siec_wyceny import zaproponuj
    from siec_gru_odslon import parametry
    torch.set_num_threads(1)
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    assert (role,source,branch) in jobs()
    folder=root/STUDY/role/source/branch
    folder.mkdir(parents=True,exist_ok=True)
    if (folder/'done.json').is_file():return
    regime=reference(exp,role,source).wejscie
    a,b,sizes,target,yv=prepare(root,role,source,branch,False,regime)
    study=optuna.create_study(study_name='recurrent_direction',direction='minimize',storage='sqlite:///'+str(folder/'optuna.sqlite3'),
                              sampler=optuna.samplers.TPESampler(seed=SEED,n_startup_trials=4),load_if_exists=True)
    def objective(trial):
        pars=zaproponuj('mlp_gru',trial) if branch=='matches' else parametry(trial,branch=='both')
        pred,*_=fit(pars,a,b,sizes,target,sequence=branch)
        return float(np.mean(np.abs(yv.y.to_numpy()-pred)))
    done=len(study.get_trials(states=(optuna.trial.TrialState.COMPLETE,)))
    study.optimize(objective,n_trials=N_TRIALS-done)
    trials=study.trials_dataframe()
    assert trials.state.eq('COMPLETE').sum()==N_TRIALS
    trials.to_csv(folder/'trials.csv',index=False)
    del a,b
    a,b,sizes,target,yt=prepare(root,role,source,branch,True,regime)
    timing={}
    pred,p,mu,sigma,count=fit(study.best_params,a,b,sizes,target,timing,branch)
    df=yt[['h','tm_eur_t','tm_eur_h','y']].copy()
    df['p_down'],df['p_zero'],df['p_up']=p.T
    df['mu_down'],df['mu_up']=mu.T
    df['sigma_down'],df['sigma_up']=sigma.T
    df['y_hat']=pred
    df.to_csv(folder/'forecasts.csv.gz')
    meta=dict(role=role,source=source,branch=branch,regime=regime,parameters=count,n_test=len(yt),trials=N_TRIALS,
              val_log_mae=study.best_value,trial=study.best_trial.number,params=study.best_params,**timing)
    tmp=folder/'done.tmp';tmp.write_text(json.dumps(meta,indent=2)+'\n');tmp.replace(folder/'done.json')
    print(role,source,branch,'complete',flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--root',type=Path,required=True)
    cli.add_argument('--worker',nargs=3)
    args=cli.parse_args()
    if args.worker:worker(args.root,*args.worker)
    else:
        def launch(job):
            subprocess.run([sys.executable,'-B',__file__,'--root',str(args.root),'--worker',*job],check=True)
        with ThreadPoolExecutor(max_workers=8) as pool:list(pool.map(launch,jobs()))
        subprocess.run([sys.executable,'-B',str(Path(__file__).with_name('sequence_results.py')),
                        '--root',str(args.root),'--export',str(args.root/STUDY/'porownanie')],check=True)
