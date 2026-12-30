"""Reconstruct feature importance, local explanations and learning curves for the selected models."""

import json
import math
import os
import sys
import time
from dataclasses import replace
from unittest.mock import patch

for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS','WYCENA_MODEL_THREADS'):
    os.environ[key]='1'

import numpy as np
import pandas as pd
import torch
from scipy.special import softmax

from evaluation import CASE, NEW, candidates, fee_cohort, read_json, winners
from mixtures import RECURRENT_STUDY, fit, mixture_median, prepare
from study_files import input_file


# Refit the frozen six-month winners and explain log changes by family and raw field.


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


def explain_scalar_models(root,output):
    exp=root/NEW
    import networks as net
    import tabular_models as trees
    from model_inputs import wczytaj_zbior
    torch.set_num_threads(1)
    directory=exp/'dane'/CASE/'zbiory'
    for d in model_rows(exp).itertuples():
        role,source,method,regime=d.grupa,d.wariant,d.metoda,d.wejscie
        tag='/'.join([role,source,method,regime]);out=output/tag
        previous=read_json(out/'run.json') if (out/'run.json').is_file() else None
        design={'permutations':IMPORTANCE_REPEATS,'field_shap_orders':IMPORTANCE_REPEATS}
        design_file=out/'importance-design.json'
        if previous and d.winner and input_file(design_file).is_file() and read_json(design_file)==design:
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
            cls=net.SiecOdslon if views else net._Siec
            class Timed(cls):
                def __init__(self,*args):
                    times['start']=time.perf_counter();super().__init__(*args);captured['model']=self
                def eval(self):
                    times['fit_end']=time.perf_counter();return super().eval()
                def forward(self,*args):
                    if not self.training:captured['test']=args[:-1]
                    return super().forward(*args)
            if views:
                days=[net.wczytaj_dni(directory/role/s/'odslony_dzienne.npz',p[0].index) for s,p in zip(('uczacy','walidacyjny','testowy'),parts)]
                a,b,sizes=net.przygotuj(pooled,xt,np.concatenate(days[:2]),days[2],matches,mt)
                with patch.object(net,'SiecOdslon',Timed):
                    pred=net.fit_readership(a,target,b,sizes,params,42)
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


# Refit validation winners for learning curves and transfer-specific grouped Shapley values.


def med(v):
    v=v.detach().double().numpy()
    return mixture_median(softmax(v[:,:3],axis=1),v[:,3:5],np.exp(v[:,5:7].clip(-3,2)))

def setup(root,role,z,final):
    from model_inputs import wczytaj_zbior
    from networks import _tabela
    folder=root/NEW/'dane'/CASE/'zbiory'
    mask=root/NEW/CASE/'selekcja_lasso' if z['mask']=='lasso' else None
    stage=('koncowy' if final else 'strojenie') if mask else None
    splits=['uczacy','walidacyjny','testowy'] if final else ['uczacy','walidacyjny']
    frames=[wczytaj_zbior(folder,role,z.source,s,folder_selekcji=mask,etap=stage)[:2] for s in splits]
    x=pd.concat([q[0] for q in frames[:-1]])
    if z.branch!='tabular':
        return (*prepare(root,role,z.source,z.branch,final,z['mask']),x)
    xt,yt=frames[-1]
    a,b,sizes=_tabela(x,xt)
    return a,b,sizes,pd.concat([q[1] for q in frames[:-1]]).y,yt,x

def packed_predictor(net,predict,x,branch,width):
    # Each GRU state depends only on its sequence; move it jointly with its feature family.
    core=net.tab_mecze if branch=='both' else net
    head=net.wynik if branch=='both' else net.output
    def representation(data,which):
        tab=data.tab if branch=='both' else data
        ix=torch.as_tensor(which)
        num,cat=tab
        packed=torch.cat([num[ix]]+[layer(cat[ix,j]) for j,layer in enumerate(core.emb)],dim=1)
        if branch=='tabular':return packed
        captured=[]
        handle=head.register_forward_pre_hook(lambda module,args:captured.append(args[0].detach()))
        try:predict(data,ix)
        finally:handle.remove()
        return torch.cat([packed,captured[0][:,width:]],dim=1)
    nums=x.select_dtypes(include='number')
    mask=nums.isna().any() & ~nums.isna().all()
    cols=[*nums.columns,*nums.columns[mask]]
    for field,layer in zip([c for c in x if c not in nums],core.emb):cols.extend([field]*layer.embedding_dim)
    nt=len(cols)
    labels=list(map(family,cols))
    if branch=='both':
        labels+=['Match events']*core.gru.hidden_size+['Public attention']*(net.odslony.hidden_size+1)
    def eval_mixed(z):
        embed=core.tab(z[:,:nt])
        fused=torch.cat([embed,z[:,nt:]],dim=1)
        return med(head(fused))
    return representation,eval_mixed,labels


def decompose(net,predict,a,b,x,yt,cases,branch,width):
    representation,eval_mixed,labels=packed_predictor(net,predict,x,branch,width)
    idx=yt.index.get_indexer(pd.MultiIndex.from_frame(cases[['tm_id','t']]))
    assert min(idx)>=0
    bg=np.random.default_rng(42).choice(len(x),32,replace=False)
    back=representation(a,bg);obs=representation(b,idx)
    assert len(labels)==back.shape[1]
    groups=list(dict.fromkeys(labels))
    gid=np.array([groups.index(s) for s in labels])
    k=len(groups)
    value=np.empty((2**k,len(cases)))
    for subset in range(2**k):
        mask=torch.from_numpy(((subset>>gid)&1).astype(bool))
        mix=torch.where(mask,obs[:,None,:],back[None,:,:])
        # Each player's known starting quotation remains the conversion factor in all coalitions.
        value[subset]=np.exp(eval_mixed(mix.reshape(-1,mix.shape[-1]))).reshape(len(cases),len(bg)).mean(1)*cases.tm_eur_t.to_numpy()
    phi=np.zeros((len(cases),k))
    for j in range(k):
        for s in range(2**k):
            if s & (1<<j)==0:phi[:,j]+=(value[s|(1<<j)]-value[s])/(k*math.comb(k-1,s.bit_count()))
    np.testing.assert_allclose(value[0]+phi.sum(1),value[-1],atol=1e-6)
    np.testing.assert_allclose(value[-1],cases.forecast,rtol=5e-7,atol=1.)
    return pd.DataFrame([dict(tm_id=d.tm_id,player=d.player,role=d.role,t=d.t,group=g,contribution_eur=phi[i,j],reference_eur=value[0,i],forecast_eur=d.forecast,origin_eur=d.tm_eur_t) for i,d in enumerate(cases.itertuples()) for j,g in enumerate(groups)])

def explain_transfers(root,out,players=None):
    torch.set_num_threads(1)
    out.mkdir(exist_ok=True,parents=True)
    cases=fee_cohort(root)
    if players is not None:
        cases=cases.loc[cases.player.isin(players)].copy()
        if set(cases.player)!=set(players):
            raise ValueError('Some requested players are absent from the transfer cohort.')
    curves=[];values=[]
    for role,z in winners(root).iterrows():
        meta=read_json(z.directory/'done.json');pars=meta['params']
        kind=None if z.branch=='tabular' else z.branch
        a,b,sizes,y,yt,_=setup(root,role,z,False)
        def epoch_trace(epoch,predict):
            for split,data,target in [('Train',a,y),('Validation',b,yt.y)]:
                pred=np.concatenate([med(predict(data,ix)) for ix in torch.arange(len(target)).split(256)])
                curves.append(dict(role=role,split=split,epoch=epoch,log_mae=np.abs(pred-target.to_numpy()).mean()))
        fit(pars,a,b,sizes,y,sequence=kind,after_epoch=epoch_trace)
        np.testing.assert_allclose(curves[-1]['log_mae'],meta['val_log_mae'],atol=1e-8)
        a,b,sizes,y,yt,x=setup(root,role,z,True)
        chosen=cases.loc[cases.role.eq(role)].copy()
        if chosen.empty: continue
        def local(net,predict):
            with torch.inference_mode():values.append(decompose(net,predict,a,b,x,yt,chosen,z.branch,pars['width']))
        pred,*_=fit(pars,a,b,sizes,y,sequence=kind,fitted_model=local)
        archived=pd.read_csv(z.directory/'forecasts.csv.gz',float_precision='round_trip').set_index(['tm_id','t'])
        np.testing.assert_allclose(pred,archived.loc[yt.index,'y_hat'],atol=1e-9,rtol=1e-9)
        print(role,z.branch,'refit and both audits passed',flush=True)
    pd.DataFrame(curves).to_csv(out/'epoch_trace.csv',index=False)
    pd.concat(values).to_csv(out/'transfer_shap.csv',index=False)


# Grouped importance of the validation-selected three-source models.


SOURCE = 'tm_fifa_statsbomb'
OUTPUT = 'Interpretacja_trzy_zrodla_tabela3'


def check_sequence_swaps(test, x, yt, predict, baseline, repeats):
    # Replay the first permutation through the raw GRU inputs, including their masks.
    rng = np.random.default_rng(SEED)
    dates = yt.index.get_level_values('t').to_numpy()
    order = np.arange(len(yt))
    for date in np.unique(dates):
        ids = np.flatnonzero(dates == date)
        order[ids] = rng.permutation(ids)
    numeric = x.select_dtypes(include='number')
    missing = numeric.isna().any() & ~numeric.isna().all()
    numeric_names = [*numeric.columns, *numeric.columns[missing]]
    cat_names = [c for c in x if c not in numeric]
    for group in ['Match events', 'Public attention']:
        tab = []
        for values, names in zip(test.tab, (numeric_names, cat_names)):
            mask = np.array([family(name) == group for name in names], dtype=bool)
            assert len(mask) == values.shape[1]
            mixed = values.clone()
            mixed[:,mask] = values[order][:,mask]
            tab.append(mixed)
        shifted = replace(test, tab=tuple(tab))
        if group == 'Match events':
            flat, starts, counts = test.mecze
            shifted.mecze = (flat, starts[order], counts[order])
        else:
            shifted.dni = tuple(values[order] for values in test.dni)
        pred = np.concatenate([med(predict(shifted, idx)) for idx in torch.arange(len(yt)).split(256)])
        delta = np.abs(yt.y.to_numpy()-pred).mean() - baseline
        np.testing.assert_allclose(delta, repeats.loc[group,'delta_log_mae'], atol=2e-8, rtol=0)


def explain_winner(root, output, role):
    winner = candidates(root).query('role == @role and source == @SOURCE and selected').iloc[0].copy()
    if winner.model != 'mixture_both':
        raise ValueError(f'Unexpected validation winner: {winner.model}')
    winner['branch'] = 'both'
    directory = root / RECURRENT_STUDY / role / SOURCE / winner.branch
    meta = read_json(directory/'done.json')
    assert meta['regime'] == winner['mask'] and meta['val_log_mae'] == winner.val
    torch.set_num_threads(1)
    print(f'{role}: refitting trial {meta["trial"]} with {winner["mask"]} tabular inputs', flush=True)
    train, test, sizes, y, yt, x = setup(root, role, winner, True)
    trained = []
    pred, prob, mu, sigma, count = fit(meta['params'], train, test, sizes, y, sequence=winner.branch,
                                       fitted_model=lambda net, predict: trained.append((net, predict)))
    net, predict = trained[0]
    archive = pd.read_csv(directory/'forecasts.csv.gz', float_precision='round_trip').set_index(['tm_id','t'])
    assert archive.index.is_unique and yt.index.equals(archive.index) and count == meta['parameters']
    parameters = ['p_down','p_zero','p_up','mu_down','mu_up','sigma_down','sigma_up','y_hat']
    np.testing.assert_allclose(np.column_stack((prob,mu,sigma,pred)), archive[parameters], atol=1e-9, rtol=1e-9)
    assert np.array_equal(pred == 0, archive.y_hat.to_numpy() == 0)
    np.testing.assert_allclose(yt.y, archive.y, atol=1e-12)
    out = output/role
    out.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode():
        encode, median, labels = packed_predictor(net, predict, x, winner.branch, meta['params']['width'])
        def packed(data, n):
            return torch.cat([encode(data, batch) for batch in torch.arange(n).split(256)])
        def forecast(rows):
            return torch.from_numpy(median(rows))
        pooled = packed(train, len(x))
        observed = packed(test, len(yt))
        assert len(labels) == observed.shape[1] == pooled.shape[1]
        packed_pred = forecast(observed).numpy()
        np.testing.assert_allclose(packed_pred, pred, atol=2e-6, rtol=2e-6)
        assert np.array_equal(packed_pred == 0, pred == 0)
        print(f'{role}: {len(yt)} archived forecasts verified; computing family permutations and SHAP', flush=True)
        explanations(forecast, pooled, observed, yt.y.to_numpy(), yt.index.get_level_values('t').to_numpy(),
                     labels, role, SOURCE, out)
        repeats = pd.read_csv(out/'permutations.csv').query('repeat == 0').set_index('group')
        check_sequence_swaps(test, x, yt, predict, np.abs(yt.y.to_numpy()-pred).mean(), repeats)
    record = dict(permutations=IMPORTANCE_REPEATS,role=role, source=SOURCE, model=winner.model, mask=winner['mask'], trial=meta['trial'],
                  validation_log_mae=winner.val, test_log_mae=np.mean(np.abs(pred-yt.y.to_numpy())),
                  n_test=len(yt), n_pooled=len(x), max_refit_error=float(abs(pred-archive.y_hat.to_numpy()).max()),
                  max_packed_error=float(abs(packed_pred-pred).max()), test_zeros=int((pred==0).sum()))
    (out/'run.json').write_text(json.dumps(record, indent=2)+'\n')
    print(f'{role}: completed', flush=True)


def importance_exhibits(root, primary):
    """Verify family summaries against all permutation repeats, local SHAP and the selected models."""
    rows, permutations = [], []
    for chosen in primary.loc[primary.source.eq(SOURCE)].itertuples():
        archive = root/RECURRENT_STUDY/chosen.role/SOURCE/'both'
        folder = root/OUTPUT/chosen.role
        run = read_json(folder/'run.json')
        assert (run['role'],run['source'],run['model'],run['mask'],run['n_test']) == (
            chosen.role, chosen.source, chosen.model, chosen.mask, chosen.n)
        assert run['permutations'] == IMPORTANCE_REPEATS
        assert run['trial'] == read_json(archive/'done.json')['trial']
        np.testing.assert_allclose([run['validation_log_mae'],run['test_log_mae']],
                                   [chosen.val,chosen.mae_log], rtol=0, atol=1e-12)
        baseline = pd.read_csv(archive/'forecasts.csv.gz',float_precision='round_trip')
        assert len(baseline) == chosen.n and baseline.y_hat.eq(0).sum() == run['test_zeros']
        local = pd.read_csv(folder/'shap_local.csv')
        summary = pd.read_csv(folder/'shap_summary.csv').set_index('group')
        groups = summary.index.tolist()
        assert local.test_row.is_unique and local.origin.value_counts().tolist() == [64,64]
        observed = baseline.iloc[local.test_row.to_numpy()]
        np.testing.assert_array_equal(local.origin,observed.t)
        np.testing.assert_allclose(local.forecast,observed.y_hat,atol=2e-6,rtol=0)
        np.testing.assert_allclose(local[groups].sum(axis=1)+local.reference,observed.y_hat,atol=2e-6,rtol=0)
        np.testing.assert_allclose(local[groups].abs().mean(), summary.mean_abs_shap, atol=1e-12)
        repeats = pd.read_csv(folder/'permutations.csv')
        assert repeats.role.eq(chosen.role).all() and repeats.source.eq(chosen.source).all()
        assert set(repeats.group)==set(groups) and not repeats.duplicated(['group','repeat']).any()
        assert set(repeats['repeat'])==set(range(IMPORTANCE_REPEATS)) and repeats.groupby('group').size().eq(IMPORTANCE_REPEATS).all()
        summary['delta_log_mae'] = repeats.groupby('group').delta_log_mae.mean()
        rows.append(summary.reset_index().assign(role=chosen.role,source=SOURCE,model=chosen.model,mask=chosen.mask))
        permutations.append(repeats.assign(model=chosen.model,mask=chosen.mask))
    assert len(rows)==2
    return {'importance.csv':pd.concat(rows,ignore_index=True).to_csv(index=False),
            'importance-permutations.csv':pd.concat(permutations,ignore_index=True).to_csv(index=False)}


# Extend the two validation winners with fixed weights initialization and hyperparameters.


CAP, PATIENCE, DELTA = 80, 10, 0.0001


def check_epochs(root, out):
    """Compare epoch budgets using the original training and validation rows only."""
    torch.set_num_threads(1)
    out.mkdir(parents=True,exist_ok=True)
    records=[]
    for role,model in winners(root).iterrows():
        archive=read_json(model.directory/'done.json')
        params=dict(archive['params'])
        original=params['epochs']
        params['epochs']=CAP
        a,b,sizes,y,yv,_=setup(root,role,model,False)
        reference=float('inf')
        last_improvement=0
        def trace(epoch,predict):
            nonlocal reference,last_improvement
            for split,data,target in [('Train',a,y),('Validation',b,yv.y)]:
                pred=np.concatenate([med(predict(data,idx)) for idx in torch.arange(len(target)).split(256)])
                error=float(np.abs(pred-target.to_numpy()).mean())
                if not np.isfinite(error):raise ValueError((role,epoch,split))
                records.append(dict(role=role,split=split,epoch=epoch,log_mae=error,original_epochs=original))
            if epoch==original:np.testing.assert_allclose(error,archive['val_log_mae'],atol=1e-8,rtol=0)
            if error<reference-DELTA:
                reference,last_improvement=error,epoch
            return epoch>=16 and epoch-last_improvement>=PATIENCE
        fit(params,a,b,sizes,y,sequence=None if model.branch=='tabular' else model.branch,after_epoch=trace)
        checkpoint=pd.DataFrame(records).query("role==@role and split=='Validation'")
        print(role,checkpoint.loc[checkpoint.log_mae.idxmin()].to_dict(),'stopped',checkpoint.epoch.max(),flush=True)
    output=out/'epochs_extended.csv'
    pending=output.with_suffix('.tmp')
    pd.DataFrame(records).to_csv(pending,index=False)
    pending.replace(output)
