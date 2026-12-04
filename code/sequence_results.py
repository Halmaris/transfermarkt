"""Reconcile each recurrent direction forecast with its tabular comparator on identical rows."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from analyse import CASE, NEW, KEY, METRICS, ROLES, SOURCES, intervals, losses, read_json, scores
from direction_model import STUDY as TAB, N_TRIALS
from direction_results import check_medians
from direction_sequences import STUDY, jobs

NAMES={'tabular':'Tabular only','matches':'Matches','views':'Readership','both':'Both sequences'}
ORDER=list(NAMES)


def load_fit(f, target):
    meta=read_json(f/'done.json')
    trials=pd.read_csv(f/'trials.csv').query("state=='COMPLETE'")
    assert len(trials)==N_TRIALS==meta['trials'] and trials.number.nunique()==N_TRIALS
    best=trials.set_index('number').loc[meta['trial']]
    np.testing.assert_allclose([best.value,trials.value.min()],meta['val_log_mae'],atol=1e-12,rtol=0.)
    for key,value in meta['params'].items():np.testing.assert_allclose(best['params_'+key],value)
    x=pd.read_csv(f/'forecasts.csv.gz',float_precision='round_trip').set_index(KEY).sort_index()
    assert x.index.is_unique and target.index.is_unique
    pd.testing.assert_index_equal(x.index,target.index)
    pd.testing.assert_frame_equal(x[['h','tm_eur_t','tm_eur_h']],target[['h','tm_eur_t','tm_eur_h']],check_dtype=False)
    np.testing.assert_allclose(x.y,np.log(target.tm_eur_h/target.tm_eur_t),atol=1e-12)
    check_medians(x)
    assert len(target)==meta['n_test']
    return meta,x


def compare(root,partial=False):
    studied=set(jobs())
    metrics=[];diff=[];settings=[];selection=[];bench=[]
    for role in ROLES:
        target=pd.read_csv(root/NEW/'dane'/CASE/'zbiory'/role/'testowy/wynik.csv.gz',float_precision='round_trip').set_index(KEY).sort_index()
        unchanged=target.tm_eur_t.eq(target.tm_eur_h).to_numpy()
        for source in SOURCES:
            paths={b:root/STUDY/role/source/b for b in ORDER[1:] if (role,source,b) in studied}
            if partial and not all((p/'done.json').is_file() for p in paths.values()):continue
            base,x=load_fit(root/TAB/role/source,target)
            fits={'tabular':(base,x)}
            for b,p in paths.items():
                meta,res=load_fit(p,target)
                assert (meta['role'],meta['source'],meta['branch'])==(role,source,b)
                assert meta['regime']==base['regime'] and set(meta['params'])==set(base['params'])|({'gru_hidden'} if b!='views' else set())|({'views_hidden'} if b!='matches' else set())
                fits[b]=(meta,res)
            val={b:m['val_log_mae'] for b,(m,_) in fits.items()}
            winner=min(fits,key=lambda b:(val[b],ORDER.index(b)))
            selection.append(dict(role=role,source=source,branch=winner,validation_log_mae=val[winner]))
            raw={}
            for b,(m,v) in fits.items():
                raw[b]=losses(target,v.y_hat.to_numpy())
                settings.append(dict(role=role,source=source,branch=b,mask=m['regime'],val_log_mae=m['val_log_mae'],trial=m['trial'],parameters=m['parameters'],
                                     fit_s=m.get('fit_s'),predict_s=m.get('predict_s'),**m['params']))
                for label,mask in [('all',np.ones(len(target),dtype=bool)),('changed',~unchanged),('unchanged',unchanged)]:
                    ms=scores(raw[b][mask])
                    metrics.append(dict(role=role,source=source,branch=b,selected=winner==b,sample=label,n=int(mask.sum()),zero_percent=100*(v.y_hat.to_numpy()[mask]==0).mean(),**dict(zip(METRICS,ms))))
            # Compare the new output head with archived scalar GRUs when that exact branch/mask was fitted.
            scalar={'matches':'mlp_gru','views':'mlp_gru_odslony','both':'mlp_gru_mecze_odslony'}
            more=[]
            persistence=losses(target,np.zeros(len(target)))[:,0]
            for b in paths:
                more.append((b,'persistence',raw[b][:,0]-persistence))
                method=scalar[b]
                folder='porownanie' if b=='matches' else 'porownanie_gru_odslon'
                old=root/NEW/CASE/folder/role/source/method/base['regime']/'prognozy_test.csv.gz'
                if not old.exists():
                    assert b=='views' and 'statsbomb' in source
                    continue
                prev=pd.read_csv(old,float_precision='round_trip').set_index(KEY).sort_index()
                assert prev.index.is_unique
                pd.testing.assert_index_equal(prev.index,target.index)
                np.testing.assert_array_equal(prev[['tm_eur_t','tm_eur_h']],target[['tm_eur_t','tm_eur_h']])
                q=prev.y_hat.to_numpy(dtype=np.float32).astype(float)
                more.append((b,'scalar_same_branches',raw[b][:,0]-losses(target,q)[:,0]))
            ci=intervals(target.index.get_level_values('tm_id'),np.column_stack([v for _,_,v in more]))
            for (b,ref,_),(est,lo,hi) in zip(more,ci):
                bench.append(dict(role=role,source=source,branch=b,reference=ref,delta_mae_eur=est,lower=lo,upper=hi))
            pairs=[(b,'tabular') for b in paths]+([('both','matches'),('both','views')] if 'both' in paths else [])
            deltas=np.column_stack([raw[b][:,0]-raw[ref][:,0] for b,ref in pairs])
            estimates=intervals(target.index.get_level_values('tm_id'),deltas)
            for (b,ref),(est,lo,hi) in zip(pairs,estimates):
                diff.append(dict(role=role,source=source,branch=b,reference=ref,delta_mae_eur=est,lower=lo,upper=hi))
    return tuple(map(pd.DataFrame,(metrics,diff,settings,selection,bench)))


def exhibits(root,n,row,table,labels):
    m,d,s,w,bench=compare(root)
    assert len(s)==24 and len(w)==8 and len(m)==72 and len(d)==24
    n['RecurrentTrials']=N_TRIALS*len(jobs())
    n['RecurrentWins']=int(w.branch.ne('tabular').sum())
    body=[]
    for role in ROLES:
        for i,source in enumerate(SOURCES):
            data=m.query('role==@role and source==@source and sample=="all"').set_index('branch')
            cols=[]
            for b in ORDER:
                if b not in data.index:
                    cols.append('---');continue
                v=data.loc[b]
                price=f'{v.mae_eur/1000:,.1f}'
                cols.append(r'\textbf{'+price+'}' if v.selected else price)
            body.append(row(('Outfield' if role=='pole' else 'GK') if i==0 else '',labels[source],*cols))
        if role==ROLES[0]:body.append(r'\addlinespace')
    for role,tag in zip(ROLES,['Out','GK']):
        winner=w[(w.role==role)&(w.source==SOURCES[-1])]
        n[tag+'RecurrentName']=NAMES[winner.iloc[0].branch].lower()
    chosen=[]
    for z in w.itertuples():
        vals=s[(s.role==z.role)&(s.source==z.source)&(s.branch==z.branch)].iloc[0]
        cell=lambda k:str(int(vals[k])) if pd.notna(vals.get(k)) else '---'
        chosen.append(row('Outfield' if z.role=='pole' else 'GK',labels[z.source],NAMES[z.branch],
                          cell('width'),cell('embedding_dim'),cell('gru_hidden'),cell('views_hidden'),
                          f'{vals.dropout:.3f}',f'{vals.lr:.5f}',cell('epochs'),f'{vals.parameters:,.0f}'))
    chosen_tex=table('lllrrrrrrrr',['Role','Inputs','Branch','$w$','Emb.','Match','View','Drop.','Rate','Ep.','Weights'],chosen)
    mae_header=['Role','Inputs',*[name+r' $\downarrow$' for name in ('Tabular','Matches','Readership','Both')]]
    return {'recurrent-optima.tex':chosen_tex,'recurrent-mae.tex':table('llrrrr',mae_header,body),
            'recurrent-metrics.csv':m.to_csv(index=False),'recurrent-contrasts.csv':d.to_csv(index=False),
            'recurrent-benchmarks.csv':bench.to_csv(index=False),'recurrent-settings.csv':s.to_csv(index=False),'recurrent-selection.csv':w.to_csv(index=False)}


def polish_report(m,d):
    """Readable report of all eligible architectures and both roles."""
    labels=dict(zip(SOURCES,['TM','TM + FIFA','TM + StatsBomb','TM + FIFA + StatsBomb']))
    names=dict(zip(ORDER,['Tylko tabela','GRU meczów','GRU odsłon','Oba GRU']))
    def num(x,digits=1):
        return f'{x:,.{digits}f}'.replace(',',' ').replace('.',',')
    out=['# Prognozowanie półrocznej zmiany wyceny z sekwencji meczów i odsłon', '',
         'Każdy z 16 wariantów sekwencyjnych otrzymał 100 prób Optuny. Punktem odniesienia jest osiem wcześniej dopasowanych sieci tabelarycznych z tym samym wyjściem probabilistycznym. Architektury porównano na tych samych obserwacjach i z tą samą maską cech tabelarycznych w ramach źródła i roli.', '']
    for role,role_name in zip(ROLES,['Gracze z pola','Bramkarze']):
        val=m.query('role==@role and sample=="all"')
        out.extend(['## '+role_name,'',f'Zbiór testowy obejmuje {num(val.n.iloc[0],0)} obserwacji zawodnik–data. Poniżej MAE w tys. euro. Pogrubienie wskazuje architekturę wybraną na walidacji przez najmniejszy log MAE.','',
                    '| Dane | Tylko tabela | Mecze | Odsłony | Obie sekwencje |','|---|---:|---:|---:|---:|'])
        for source in SOURCES:
            x=val[val.source==source].set_index('branch')
            cells=[labels[source]]
            for b in ORDER:
                if b not in x.index:
                    cells.append('—')
                else:
                    v=num(x.loc[b,'mae_eur']/1000)
                    cells.append('**'+v+'**' if x.loc[b,'selected'] else v)
            out.append('| '+' | '.join(cells)+' |')
        out.extend(['','Wariant TM + FIFA + StatsBomb. Różnica MAE jest liczona względem sieci tabelarycznej. Przedziały 95% wykorzystują parowany bootstrap z losowaniem zawodników.','','| Model | MAE (tys. EUR) | RMSE (tys. EUR) | MAPE (%) | Różnica MAE [95% PU], tys. EUR |','|---|---:|---:|---:|---:|'])
        for x in val[val.source==SOURCES[-1]].itertuples():
            subset=d[(d.role==role)&(d.source==x.source)&(d.branch==x.branch)&(d.reference=='tabular')]
            ci='—' if subset.empty else ' '.join([num(subset.iloc[0].delta_mae_eur/1000),'['+num(subset.iloc[0].lower/1000)+' do '+num(subset.iloc[0].upper/1000)+']'])
            out.append('| '+' | '.join([names[x.branch],num(x.mae_eur/1000),num(x.rmse_eur/1000),num(x.mape_proc,2),ci])+' |')
        out.append('')
    return '\n'.join(out)+'\n'


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--root',type=Path,required=True)
    cli.add_argument('--partial',action='store_true',help='Show only source/role pairs for which all candidate branches have finished.')
    cli.add_argument('--export',type=Path,help='Save the complete comparison tables to this directory.')
    args=cli.parse_args()
    m,d,settings,w,bench=compare(args.root,args.partial)
    if args.export:
        if len(w)!=8:raise ValueError('All eight role/source pairs are required before export.')
        args.export.mkdir(parents=True,exist_ok=True)
        for name,df in [('metrics',m),('contrasts',d),('settings',settings),('selection',w),('benchmarks',bench)]:
            out=args.export/(name+'.csv')
            temp=out.with_suffix('.tmp')
            df.to_csv(temp,index=False);temp.replace(out)
        note=args.export/'porownanie.md'
        temp=note.with_suffix('.tmp');temp.write_text(polish_report(m,d));temp.replace(note)
    print(f'Completed {len(w)}/8 role/source pairs.')
    if len(w):
        print(m.query('sample=="all"')[['role','source','branch','selected','n','mae_eur','rmse_eur','mape_proc']].round(2).to_string(index=False))
