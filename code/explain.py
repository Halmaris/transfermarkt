"""Refit the frozen six-month winners and explain log changes by family and raw field."""
import argparse
import json
import math
import os
from pathlib import Path
import sys
import time
from unittest.mock import patch

for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS','WYCENA_MODEL_THREADS'):
    os.environ[key]='1'

import numpy as np
import pandas as pd
import torch

from analyse import CASE, NEW, ROLES, SOURCES, read_json

GROUPS=('Valuation history','Player and club context','Club appearances','Injury history','Contract','Public attention','International career','EA ratings','Match events')
SEED=42
IMPORTANCE_REPEATS = 100


def family(field):
    if field.startswith('fifa_'):return GROUPS[7]
    if field.startswith('sb_'):return GROUPS[8]
    if field.startswith('wiki_'):return GROUPS[5]
    if field.startswith('contract_'):return GROUPS[4]
    if 'kadry' in field or 'kadra' in field or field=='national_team_level':return GROUPS[6]
    if 'uraz' in field or 'doniesien' in field:return GROUPS[3]
    if 'wycen' in field or 'wpis' in field or 'zmiana_log' in field:return GROUPS[0]
    if field in ('tm_wiek','tm_klub','tm_kraj_urodzenia','tm_liga','tm_kraj_ligi','tm_pozycja'):return GROUPS[1]
    if field.startswith(('tm_minuty','tm_gole','tm_stracone','tm_czyste','tm_dni_od_meczu','tm_mecze','tm_asysty','tm_pelne')):return GROUPS[2]
    raise ValueError(f'Unclassified predictor {field}')


def model_rows(exp):
    df=pd.read_csv(exp/'porownanie_440/wybor_walidacyjny.csv')
    winners=df.query("badanie==@CASE and proba=='wszystkie' and scenariusz=='uzupelnione' and wybor=='globalny'").copy()
    winners['winner']=True
    scores=pd.read_csv(exp/'porownanie_440/metryki.csv')
    families=scores.query("badanie==@CASE and proba=='wszystkie' and scenariusz=='uzupelnione' and wariant=='tm_fifa_statsbomb'").copy()
    families['priority']=families.wejscie.ne('pelne')
    families=families.sort_values(['mae_log_walidacja','priority']).drop_duplicates(['grupa','metoda'])
    families['winner']=False
    return pd.concat([winners,families]).drop_duplicates(['grupa','wariant','metoda','wejscie'])


def explanations(model, pooled, test, y, dates, cols, role, source, out):
    """Exact coalition enumeration against a sampled empirical reference; PFI within each origin."""
    labels=list(dict.fromkeys(cols))
    masks=[np.array(cols)==g for g in labels]
    rng=np.random.default_rng(SEED)
    common=dict(role=role,source=source)
    test_np=test.numpy()
    baseline=model(test).numpy()
    loss=np.abs(y-baseline).mean()
    pfi=[]
    for rep in range(IMPORTANCE_REPEATS):
        order=np.arange(len(y))
        for t in np.unique(dates):
            idx=np.flatnonzero(dates==t);order[idx]=rng.permutation(idx)
        for group,mask in zip(labels,masks):
            mixed=test_np.copy()
            mixed[:,mask]=test_np[order][:,mask]
            pfi.append(dict(**common,group=group,repeat=rep,delta_log_mae=np.abs(y-model(torch.from_numpy(mixed)).numpy()).mean()-loss))
    # Equal-sized origin samples give each date equal weight in the reported mean absolute SHAP.
    rng=np.random.default_rng(SEED+1)
    ids=np.concatenate([rng.choice(np.flatnonzero(dates==t),64,replace=False) for t in np.unique(dates)])
    back_ids=rng.choice(len(pooled),32,replace=False)
    obs=test_np[ids];back=pooled.numpy()[back_ids];n=len(labels)
    value=np.empty((2**n,len(ids)),dtype=float)
    for subset in range(2**n):
        take=np.zeros(obs.shape[1],dtype=bool)
        for g in range(n):
            if subset & (1<<g):take |= masks[g]
        xx=np.where(take[None,None,:],obs[:,None,:],back[None,:,:])
        value[subset]=model(torch.from_numpy(xx.reshape(-1,obs.shape[1]))).reshape(len(obs),len(back)).double().mean(1).numpy()
    phi=np.zeros((len(ids),n))
    for j in range(n):
        for subset in range(2**n):
            if not (subset & (1<<j)):
                phi[:,j]+=(value[subset|(1<<j)]-value[subset])/(n*math.comb(n-1,subset.bit_count()))
    np.testing.assert_allclose(value[0]+phi.sum(axis=1),baseline[ids],atol=2e-6)
    details=pd.DataFrame(phi,columns=labels).assign(test_row=ids,origin=dates[ids],reference=value[0],forecast=baseline[ids])
    details.to_csv(out/'shap_local.csv',index=False)
    pd.DataFrame(pfi).to_csv(out/'permutations.csv',index=False)
    pd.DataFrame({'group':labels,'mean_abs_shap':np.abs(phi).mean(axis=0)}).to_csv(out/'shap_summary.csv',index=False)


def field_explanations(model, pooled, test, y, dates, fields, out):
    """Shuffle complete raw fields and approximate their SHAP values with paired paths."""
    labels=list(dict.fromkeys(fields));encoded=np.array(fields)
    groups=[np.flatnonzero(encoded==label) for label in labels]
    rng=np.random.default_rng(SEED+7)
    sample=np.concatenate([rng.choice(np.flatnonzero(dates==t),256,replace=False) for t in np.unique(dates)])
    obs=test[sample].numpy()
    base=np.abs(y[sample]-model(test[sample]).numpy()).mean()
    changes=np.zeros((IMPORTANCE_REPEATS,len(groups)))
    for k in range(len(changes)):
        order=np.arange(len(obs))
        for t in np.unique(dates):
            idx=np.flatnonzero(dates[sample]==t);order[idx]=rng.permutation(idx)
        for j,g in enumerate(groups):
            xx=obs.copy();xx[:,g]=obs[order][:,g]
            changes[k,j]=np.abs(y[sample]-model(torch.from_numpy(xx)).numpy()).mean()-base
    selected=np.r_[np.arange(32),np.arange(256,288)]
    x=obs[selected];phi=np.zeros((len(x),len(groups)),dtype=float)
    # Each reference contributes a random ordering and its reverse.
    assert IMPORTANCE_REPEATS % 2 == 0
    path_rng=np.random.default_rng(SEED+8)
    refs=pooled[path_rng.choice(len(pooled),IMPORTANCE_REPEATS//2,replace=False)].numpy()
    reference=model(torch.from_numpy(refs)).double().mean().item()
    for ref in refs:
        order=path_rng.permutation(len(groups))
        for sequence in (order,order[::-1]):
            z=np.repeat(ref[None,:],len(x),axis=0)
            last=model(torch.from_numpy(z)).double().numpy()
            for j in sequence:
                g=groups[j];z[:,g]=x[:,g]
                cur=model(torch.from_numpy(z)).double().numpy()
                phi[:,j]+=cur-last;last=cur
    phi/=2*len(refs)
    pred=model(torch.from_numpy(x)).numpy()
    np.testing.assert_allclose(reference+phi.sum(1),pred,atol=2e-6)
    pd.DataFrame(changes,columns=labels).rename_axis('repeat').to_csv(out/'field_permutations.csv')
    pd.DataFrame(phi,columns=labels).assign(test_row=sample[selected],origin=dates[sample[selected]],reference=reference,forecast=pred).to_csv(out/'field_local.csv',index=False)
    pd.DataFrame({'field':labels,'family':[family(c) for c in labels],'delta_log_mae':changes.mean(axis=0),'mean_abs_shap':np.abs(phi).mean(axis=0)}).to_csv(out/'field_importance.csv',index=False)


def run(root,output):
    exp=root/NEW
    sys.path.insert(0,str(Path(__file__).resolve().parent))
    sys.path.insert(0,str(root/'Modele/python-catboost'))
    import siec_wyceny as net
    import siec_gru_odslon as daily
    import modele_drzewa_gam as trees
    from strojenie_optuna import wczytaj_zbior
    torch.set_num_threads(1)
    directory=exp/'dane'/CASE/'zbiory'
    for d in model_rows(exp).itertuples():
        role,source,method,regime=d.grupa,d.wariant,d.metoda,d.wejscie
        tag='/'.join([role,source,method,regime]);out=output/tag
        previous=read_json(out/'run.json') if (out/'run.json').is_file() else None
        design={'permutations':IMPORTANCE_REPEATS,'field_shap_orders':IMPORTANCE_REPEATS}
        design_file=out/'importance-design.json'
        if previous and d.winner and design_file.is_file() and read_json(design_file)==design:
            required=('permutations.csv','shap_local.csv','shap_summary.csv','field_permutations.csv','field_importance.csv','field_local.csv')
            if all((out/file).is_file() for file in required):continue
        if previous and not d.winner and (method.startswith('mlp') or 'size' in previous):continue
        out.mkdir(parents=True,exist_ok=True)
        seq=method in ('mlp_gru','mlp_gru_mecze_odslony')
        views=method.endswith('_odslony')
        folder=exp/CASE/('porownanie_gru_odslon' if views else 'porownanie')/tag
        params=read_json(folder/'parametry.json')['wybrane']
        mask=exp/CASE/'selekcja_lasso' if regime=='lasso' else None
        parts=[wczytaj_zbior(directory,role,source,split,seq,folder_selekcji=mask,etap='koncowy' if mask else None) for split in ('uczacy','walidacyjny','testowy')]
        x,y,m=parts[0];v,yv,mv=parts[1];xt,yt,mt=parts[2]
        pooled=pd.concat([x,v]);target=pd.concat([y,yv]).y
        matches=pd.concat([m,mv]) if seq else None
        archive=pd.read_csv(folder/'prognozy_test.csv.gz').set_index(['tm_id','t']).loc[xt.index]
        record=dict(role=role,source=source,method=method,regime=regime,winner=bool(d.winner),params=params,n_train=len(pooled),n_test=len(yt))
        print(tag,flush=True)
        if method.startswith('mlp'):
            # Capture the actual final fit from the archived functions, without changing their operations or RNG.
            times={};captured={}
            cls=daily.SiecOdslon if views else net._Siec
            class Timed(cls):
                def __init__(self,*args):
                    times['start']=time.perf_counter();super().__init__(*args);captured['model']=self
                def eval(self):
                    times['fit_end']=time.perf_counter();return super().eval()
                def forward(self,*args):
                    if not self.training:captured['test']=args[:-1]
                    return super().forward(*args)
            if views:
                days=[daily.wczytaj_dni(directory/role/s/'odslony_dzienne.npz',p[0].index) for s,p in zip(('uczacy','walidacyjny','testowy'),parts)]
                a,b,sizes=daily.przygotuj(pooled,xt,np.concatenate(days[:2]),days[2],matches,mt)
                with patch.object(daily,'SiecOdslon',Timed):
                    pred=daily.dopasuj(a,target,b,sizes,params,42)
            else:
                with patch.object(net,'_Siec',Timed):
                    pred=net.dopasuj(method,params,pooled,target,xt,seed=42,mecze=matches,mecze_eval=mt)
            mod=captured['model'];args=captured['test']
            record['fit_s']=times['fit_end']-times['start']
            record['parameters']=sum(p.numel() for p in mod.parameters() if p.requires_grad)
            with torch.inference_mode():
                elapsed=[]
                for _ in range(5):
                    start=time.perf_counter()
                    batches=[mod(*args,idx) for idx in torch.arange(len(yt)).split(256)]
                    elapsed.append(time.perf_counter()-start)
                np.testing.assert_allclose(torch.cat(batches).numpy(),pred,atol=1e-7)
                record['predict_s']=float(np.median(elapsed))
                if d.winner:
                    assert not seq
                    tabmod=mod.tab_mecze if views else mod
                    train_tab,test_tab,_=net._tabela(pooled,xt)
                    numeric=pooled.select_dtypes(include='number').columns.tolist()
                    cats=[c for c in pooled if c not in numeric]
                    fields=numeric+[c for c in numeric if pooled[c].isna().any() and not pooled[c].isna().all()]
                    for c,emb in zip(cats,tabmod.emb):fields += [c]*emb.embedding_dim
                    def encoded(tab,rows):
                        numbers,cats=tab
                        chunks=[numbers]+[layer(cats[:,j]) for j,layer in enumerate(tabmod.emb)]
                        if views:
                            sequence,avail=rows.dni
                            state=torch.zeros(len(numbers),mod.odslony.hidden_size)
                            for idx in torch.where(avail)[0].split(256):
                                if len(idx):state[idx]=mod.odslony(sequence[idx])[1][0]
                            chunks.extend([state,avail[:,None].float()])
                        return torch.cat(chunks,dim=1)
                    train_z=encoded(train_tab,a if views else None)
                    test_z=encoded(test_tab,b if views else None)
                    width=len(fields)
                    def predict(z):
                        rep=tabmod.tab(z[:,:width])
                        if views:return mod.wynik(torch.cat([rep,z[:,width:]],dim=1)).ravel()
                        return mod.output(rep).ravel()
                    fields += ['wiki_sequence']*(test_z.shape[1]-len(fields))
                    np.testing.assert_allclose(predict(test_z).numpy(),pred,atol=3e-6)
                    field_explanations(predict,train_z,test_z,yt.y.to_numpy(),xt.index.get_level_values('t').to_numpy(),fields,out)
                    explanations(predict,train_z,test_z,yt.y.to_numpy(),xt.index.get_level_values('t').to_numpy(),[family(c) for c in fields],role,source,out)
        else:
            # Profile only the estimator fit and predict calls, or the solve and multiplication for GAM.
            import inspect
            if method in ('rf','catboost'):
                if method=='rf':cls=trees.RandomForestRegressor
                else:
                    from catboost import CatBoostRegressor as cls
                fit,predict=cls.fit,cls.predict
                def measure(fn,key):
                    def timed(self,*args,**kwargs):
                        start=time.perf_counter();result=fn(self,*args,**kwargs);record[key]=time.perf_counter()-start
                        if key=='fit_s':
                            record['size']=int(sum(e.tree_.n_leaves for e in self.estimators_)) if method=='rf' else int(sum(self.get_tree_leaf_counts()))
                        return result
                    return timed
                with patch.object(cls,'fit',measure(fit,'fit_s')),patch.object(cls,'predict',measure(predict,'predict_s')):
                    pred=trees.dopasuj(method,params,pooled,target,xt,seed=42)
            else:
                lines,first=inspect.getsourcelines(trees._gam)
                line=first+next(i for i,s in enumerate(lines) if 'prediction = ze @' in s)
                stamp={}
                def inside(frame,event,arg):
                    if event=='line' and frame.f_lineno==line:
                        record['size']=len(frame.f_locals['coef']);stamp['predict']=time.perf_counter()
                    if event=='return':stamp['end']=time.perf_counter()
                    return inside
                def trace(frame,event,arg):
                    if frame.f_code==trees._gam.__code__:stamp['start']=time.perf_counter();return inside
                sys.settrace(trace)
                try:pred=trees.dopasuj(method,params,pooled,target,xt,seed=42)
                finally:sys.settrace(None)
                record.update(fit_s=stamp['predict']-stamp['start'],predict_s=stamp['end']-stamp['predict'])
        expected=archive.y_hat.to_numpy(dtype='float32' if method.startswith('mlp') else 'float64')
        record['max_prediction_difference']=float(np.max(np.abs(pred-expected)))
        np.testing.assert_allclose(pred,expected,rtol=2e-6,atol=2e-6)
        if d.winner and previous:
            # Refresh explanations from the identical fit; retain its original timing measurements.
            for key in ('role','source','method','regime','params','n_train','n_test','parameters'):
                assert previous[key]==record[key],(tag,key)
        else:
            (out/'run.json').write_text(json.dumps(record,indent=2)+'\n')
        if d.winner:
            design_file.write_text(json.dumps(design,indent=2)+'\n')

if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--root',required=True,type=Path);cli.add_argument('--out',required=True,type=Path)
    opt=cli.parse_args();run(opt.root,opt.out)
