"""Refit validation winners for learning curves and transfer-specific grouped Shapley values."""
import argparse
import math
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import torch
from scipy.special import softmax
from analyse import NEW,CASE,read_json
from direction_model import fit,mixture_median
from direction_sequences import prepare
from explain import family
from transfers_revision import winners,fee_cohort,named

def med(v):
    v=v.detach().double().numpy()
    return mixture_median(softmax(v[:,:3],axis=1),v[:,3:5],np.exp(v[:,5:7].clip(-3,2)))

def setup(root,role,z,final):
    from strojenie_optuna import wczytaj_zbior
    from siec_wyceny import _tabela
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

def run(root,out):
    sys.path.insert(0,str(Path(__file__).resolve().parent))
    torch.set_num_threads(1)
    out.mkdir(exist_ok=True,parents=True)
    cases=named(root,fee_cohort(root))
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
        chosen=cases.loc[cases.player.isin(['Victor Froholdt','Sebastian Szymański','Lucas Chevalier']) & cases.role.eq(role)].copy()
        def local(net,predict):
            with torch.inference_mode():values.append(decompose(net,predict,a,b,x,yt,chosen,z.branch,pars['width']))
        pred,*_=fit(pars,a,b,sizes,y,sequence=kind,fitted_model=local)
        archived=pd.read_csv(z.directory/'forecasts.csv.gz',float_precision='round_trip').set_index(['tm_id','t'])
        np.testing.assert_allclose(pred,archived.loc[yt.index,'y_hat'],atol=1e-9,rtol=1e-9)
        print(role,z.branch,'refit and both audits passed',flush=True)
    pd.DataFrame(curves).to_csv(out/'epoch_trace.csv',index=False)
    pd.concat(values).to_csv(out/'transfer_shap.csv',index=False)

if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--root',required=True,type=Path)
    args=cli.parse_args();run(args.root,args.root/'Interpretacja_transferow')
