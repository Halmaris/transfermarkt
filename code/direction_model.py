"""Fit a three-direction mixture MLP on the frozen six-month forecasting panel."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys
import time

for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[name]='1'

import numpy as np
import optuna
import pandas as pd
from scipy.special import ndtri, softmax
import torch
from torch import nn
from torch.nn import functional as F

from analyse import CASE, NEW, ROLES, SOURCES, read_json

STUDY='Eksperyment_kierunek_100'
N_TRIALS=100
SEED=42


def mixture_median(p, mu, sigma):
    """Invert the mixture CDF, retaining the point mass at zero exactly."""
    y=np.zeros(len(p))
    for j,k,sign in [(0,0,-1.),(2,1,1.)]:
        move=p[:,j]>.5
        q=1.-.5/p[move,j]
        y[move]=sign*np.exp(mu[move,k]+sigma[move,k]*ndtri(q))
    return y


def reference(exp, role, source):
    rows=pd.read_csv(exp/'porownanie_440/metryki.csv')
    rows=rows.query("badanie==@CASE and grupa==@role and wariant==@source and scenariusz=='uzupelnione' and proba=='wszystkie' and metoda=='mlp'").copy()
    assert len(rows)==2
    rows['priority']=rows.wejscie.ne('pelne')
    return rows.sort_values(['mae_log_walidacja','priority']).iloc[0]


def fit(params, a, b, sizes, target, timing=None, sequence=None, after_epoch=None, fitted_model=None):
    """Train the shared encoder and seven outputs by joint negative log likelihood."""
    from siec_wyceny import _Siec
    start=time.perf_counter()
    torch.manual_seed(SEED)
    if sequence is None:
        net=_Siec(a[0].shape[1],sizes,0,params)
        predict=lambda data,idx:net(data,None,idx)
        head=net.output
    elif sequence=='matches':
        net=_Siec(a.tab[0].shape[1],sizes,a.mecze[0].shape[1],params)
        predict=lambda data,idx:net(data.tab,data.mecze,idx)
        head=net.output
    else:
        from siec_gru_odslon import SiecOdslon
        net=SiecOdslon(a,sizes,params)
        predict=net
        head=net.wynik
    out=nn.Linear(params['width']//2,7)
    head[-1]=out
    y=torch.from_numpy(target.to_numpy(dtype=np.float32,copy=True))
    direction=(y.sign()+1).long()
    side=(y>0).long()
    moving=(y!=0).float()
    magnitude=y.abs().clamp_min(1e-12).log()
    with torch.no_grad():
        counts=torch.bincount(direction,minlength=3)
        assert torch.all(counts>0)
        out.bias[:3].copy_((counts/counts.sum()).log())
        for j,k in [(0,0),(2,1)]:
            v=magnitude[direction==j]
            out.bias[3+k]=v.mean()
            out.bias[5+k]=v.std(unbiased=False).log()
    opt=torch.optim.AdamW(net.parameters(),lr=params['lr'])
    for epoch in range(params['epochs']):
        for idx in torch.randperm(len(y)).split(256):
            v=predict(a,idx)
            k=side[idx,None]
            loc=v[:,3:5].gather(1,k).ravel()
            logsd=v[:,5:7].gather(1,k).ravel().clamp(-3.,2.)
            conditional=logsd+.5*((magnitude[idx]-loc)*(-logsd).exp()).square()
            loss=F.cross_entropy(v[:,:3],direction[idx])+(moving[idx]*conditional).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        if after_epoch is not None:
            net.eval()
            with torch.inference_mode():
                stop=after_epoch(epoch+1,predict)
            if stop:
                break
            net.train()
    fitted=time.perf_counter()
    net.eval()
    with torch.inference_mode():
        count=len(b[0]) if sequence is None else len(b.tab[0])
        batch=1024 if sequence is None else 256
        v=torch.cat([predict(b,i) for i in torch.arange(count).split(batch)]).numpy().astype('float64')
    p=softmax(v[:,:3],axis=1)
    mu=v[:,3:5]
    sigma=np.exp(np.clip(v[:,5:7],-3.,2.))
    pred=mixture_median(p,mu,sigma)
    if not np.isfinite(np.column_stack([pred,p,mu,sigma])).all():
        raise ValueError('Non-finite mixture parameters')
    if timing is not None:
        timing.update(fit_s=fitted-start,predict_s=time.perf_counter()-fitted)
    if fitted_model is not None:
        fitted_model(net,predict)
    return pred,p,mu,sigma,sum(z.numel() for z in net.parameters())


def worker(root,role,source):
    from optuna.trial import TrialState
    exp=root/NEW
    frozen=Path(__file__).resolve().parent
    sys.path.insert(0,str(frozen))
    from siec_wyceny import _tabela,zaproponuj
    from strojenie_optuna import wczytaj_zbior
    torch.set_num_threads(1)
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    ref=reference(exp,role,source)
    mask=exp/CASE/'selekcja_lasso' if ref.wejscie=='lasso' else None
    directory=exp/'dane'/CASE/'zbiory'
    out=root/STUDY/role/source
    out.mkdir(parents=True,exist_ok=True)
    if (out/'done.json').is_file():return
    def read(split,stage):
        x,y,_=wczytaj_zbior(directory,role,source,split,folder_selekcji=mask,etap=stage if mask else None)
        np.testing.assert_allclose(y.y,np.log(y.tm_eur_h/y.tm_eur_t),atol=1e-10)
        assert x.index.is_unique and x.index.equals(y.index)
        return x,y
    x,y=read('uczacy','strojenie');v,yv=read('walidacyjny','strojenie')
    assert set(x.index).isdisjoint(v.index) and y.h.max()<=v.index.get_level_values('t').min()
    a,b,sizes=_tabela(x,v)
    storage='sqlite:///'+str(out/'optuna.sqlite3')
    study=optuna.create_study(study_name='direction',direction='minimize',storage=storage,load_if_exists=True,
                              sampler=optuna.samplers.TPESampler(seed=SEED,n_startup_trials=4))
    def objective(trial):
        pred,*_=fit(zaproponuj('mlp',trial),a,b,sizes,y.y)
        return float(np.mean(np.abs(yv.y.to_numpy()-pred)))
    done=len(study.get_trials(states=(TrialState.COMPLETE,)))
    def progress(st,trial):
        if (trial.number+1)%10==0:
            print(f'{role}/{source} {trial.number+1} trials; validation {st.best_value:.5f}',flush=True)
    study.optimize(objective,n_trials=N_TRIALS-done,callbacks=[progress])
    trials=study.trials_dataframe()
    assert sum(trials.state=='COMPLETE')==N_TRIALS
    trials.to_csv(out/'trials.csv',index=False)
    params=study.best_params
    x,y=read('uczacy','koncowy');v,yv=read('walidacyjny','koncowy');xt,yt=read('testowy','koncowy')
    pooled=pd.concat([x,v]);target=pd.concat([y,yv])
    assert pooled.index.is_unique and set(pooled.index).isdisjoint(xt.index) and target.h.max()<=xt.index.get_level_values('t').min()
    a,b,sizes=_tabela(pooled,xt)
    start=time.perf_counter()
    pred,prob,mu,sigma,n=fit(params,a,b,sizes,target.y)
    result=yt[['h','tm_eur_t','tm_eur_h','y']].copy()
    for j,name in enumerate(('p_down','p_zero','p_up')):result[name]=prob[:,j]
    result['mu_down'],result['mu_up']=mu.T
    result['sigma_down'],result['sigma_up']=sigma.T
    result['y_hat']=pred
    result.to_csv(out/'forecasts.csv.gz')
    meta=dict(role=role,source=source,regime=ref.wejscie,n_test=len(yt),parameters=n,fit_and_predict_s=time.perf_counter()-start,
              val_log_mae=study.best_value,trial=study.best_trial.number,params=params,trials=N_TRIALS,torch=torch.__version__,optuna=optuna.__version__)
    pending=out/'done.tmp'
    pending.write_text(json.dumps(meta,indent=2)+'\n')
    pending.replace(out/'done.json')
    print(f'{role}/{source} finished',flush=True)


def verify_fits(root):
    """Independently refit the selected specifications in sequence and verify every output."""
    exp=root/NEW
    sys.path.insert(0,str(Path(__file__).resolve().parent))
    from siec_wyceny import _tabela
    from strojenie_optuna import wczytaj_zbior
    torch.set_num_threads(1)
    directory=exp/'dane'/CASE/'zbiory'
    for role in ROLES:
        for source in SOURCES:
            f=root/STUDY/role/source
            meta=read_json(f/'done.json')
            mask=exp/CASE/'selekcja_lasso' if meta['regime']=='lasso' else None
            rows=[wczytaj_zbior(directory,role,source,s,folder_selekcji=mask,etap='koncowy' if mask else None) for s in ('uczacy','walidacyjny','testowy')]
            x=pd.concat([rows[0][0],rows[1][0]])
            xt=rows[2][0]
            target=pd.concat([rows[0][1],rows[1][1]]).y
            a,b,sizes=_tabela(x,xt)
            profile={}
            y,p,mu,sigma,count=fit(meta['params'],a,b,sizes,target,timing=profile)
            original=pd.read_csv(f/'forecasts.csv.gz',float_precision='round_trip').set_index(['tm_id','t'])
            pd.testing.assert_index_equal(original.index,xt.index)
            cols=['y_hat','p_down','p_zero','p_up','mu_down','mu_up','sigma_down','sigma_up']
            difference=np.max(np.abs(original[cols].to_numpy()-np.column_stack([y,p,mu,sigma])))
            assert difference<1e-10 and count==meta['parameters']
            profile.update(max_abs_difference=difference,parameters=count)
            (f/'refit.json').write_text(json.dumps(profile,indent=2)+'\n')


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--root',required=True,type=Path)
    cli.add_argument('--worker',nargs=2,metavar=('ROLE','SOURCE'))
    cli.add_argument('--verify-fits',action='store_true')
    args=cli.parse_args()
    if args.verify_fits:
        verify_fits(args.root)
        return
    if args.worker:
        worker(args.root,*args.worker)
        return
    jobs=[(role,source) for role in ROLES for source in SOURCES]
    def launch(job):
        subprocess.run([sys.executable,'-B',__file__,'--root',str(args.root),'--worker',*job],check=True)
    with ThreadPoolExecutor(max_workers=8) as pool:list(pool.map(launch,jobs))


if __name__=='__main__':main()
