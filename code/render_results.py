"""Generate article tables and vector plots or check them against the frozen results."""
import argparse
import ast
import hashlib
import io
import re
from pathlib import Path

import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analyse import CASE, DRAWS, KEY, METRICS, NEW, OLD, ROLES, SOURCES, analyse, intervals, read_json

HERE = Path(__file__).resolve().parent
LABELS = {'persistence':'Persistence','tm':'TM','tm_fifa':'TM + EA','tm_statsbomb':'TM + SB','tm_fifa_statsbomb':'TM + EA + SB'}
ROLE = {'pole':'Outfield', 'bramka':'Goalkeepers'}
MODEL = {'mlp':'MLP','mlp_gru_odslony':'MLP + views','mlp_gru':'MLP + matches','mlp_gru_mecze_odslony':'MLP + both GRUs','rf':'Random forest','gam':'GAM','catboost':'CatBoost'}
INK, TEAL, RED = '#212d38', '#15559B', '#B84B00'
mpl.rcParams.update({'font.size':9,'font.family':'DejaVu Sans','axes.spines.top':False,'axes.spines.right':False,'text.color':INK,'axes.labelcolor':INK,'pdf.fonttype':42,'axes.linewidth':.65})


def row(*cells):
    return ' & '.join(map(str,cells)) + r' \\'


def table(alignment,header,rows):
    return '\n'.join([r'\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}'+alignment+'@{}}',r'\toprule',row(*header),r'\midrule',*rows,r'\bottomrule',r'\end{tabular*}'])+'\n'


def vector(fig):
    buf=io.BytesIO()
    fig.savefig(buf,format='pdf',metadata={'CreationDate':None,'ModDate':None},facecolor='white')
    plt.close(fig)
    return buf.getvalue()


def forest(data):
    fig,axes=plt.subplots(1,2,figsize=(6.1,2.38),sharex=True)
    for ax,role in zip(axes,ROLES):
        for j,(label,stats) in enumerate(data[role].items()):
            est,lo,hi=stats/1000
            colour=TEAL if role=='pole' else RED
            line,=ax.plot([lo,hi],[j,j],color=colour,lw=1.5,marker='|',ms=6)
            dot,=ax.plot(est,j,'o' if role=='pole' else 'D',color=colour,ms=4.5)
            np.testing.assert_array_equal(line.get_xdata(),[lo,hi])
            np.testing.assert_array_equal(dot.get_xdata(),[est])
        ax.axvline(0,color='#87929a',lw=.8,ls='--',zorder=0)
        ax.set_yticks(range(4),['Add EA to TM','Add events to TM','Add EA to TM + events','Add events to TM + EA'] if role=='pole' else [])
        ax.set_ylim(3.5,-.5)
        ax.tick_params(axis='y',length=0,labelsize=8)
        ax.spines['left'].set_visible(False)
        ax.set_title(ROLE[role],fontweight='bold',loc='left',fontsize=10)
    fig.subplots_adjust(left=.245,right=.98,bottom=.25,top=.83,wspace=.10)
    fig.supxlabel('Difference in mean absolute error (EUR thousands)',fontsize=9,y=.03)
    return vector(fig)


def horizon(data):
    fig,axes=plt.subplots(1,2,figsize=(6.1,2.6),sharey=True)
    records=[]
    for ax,role in zip(axes,ROLES):
        annual=data['rok_urazy',role]
        six=data[CASE,role].loc[annual.index]
        assert six.index.equals(annual.index) and six.tm_eur_t.equals(annual.tm_eur_t)
        for i,(case,df) in enumerate([('Six months', six),('One year',annual)]):
            for j,(sample,sub) in enumerate([('All',df),('Changed',df[df.tm_eur_h!=df.tm_eur_t])]):
                ys=[np.abs(sub[f]-sub.tm_eur_h).mean()/1e6 for f in ('tm_eur_t','forecast')]
                x=i*2.7+j
                ax.plot([x,x],ys,color='#a5afae',lw=1.4)
                for k,marker,col,lab in [(0,'o','#606770','Persistence'),(1,'D',TEAL,'Three sources')]:
                    dot,=ax.plot(x,ys[k],marker,ms=5,color=col,mfc='white' if k==0 else col,label=lab if i==0 and j==0 else None)
                    np.testing.assert_array_equal(dot.get_ydata(),[ys[k]])
                records.append((role,case,sample,len(sub),*ys))
        ax.set_title(ROLE[role],loc='left',fontsize=10,fontweight='bold')
        ax.set_xticks([0,1,2.7,3.7],['All','Changed','All','Changed'],fontsize=8)
        ax.set_xlim(-.48,4.2)
        for x,t in [(.5,'Six months'),(3.2,'One year')]:
            ax.text(x,-.20,t,ha='center',transform=ax.get_xaxis_transform(),fontsize=8)
        ax.set_ylim(bottom=0)
    axes[0].set_ylabel('MAE (EUR million)')
    fig.subplots_adjust(left=.11,right=.98,top=.79,bottom=.22,wspace=.15)
    fig.legend(*axes[0].get_legend_handles_labels(),loc='upper center',ncol=2,frameon=False,bbox_to_anchor=(.57,1.04))
    return vector(fig),pd.DataFrame(records,columns=['role','horizon','sample','n','persistence_MAE_million','model_MAE_million'])


def search_table(frozen):
    descr={'knots':'Spline knots','smooth':'smoothness','ridge':'ridge penalty','iterations':'Trees','depth':'depth','learning_rate':'learning rate','l2_leaf_reg':'leaf penalty','n_estimators':'Trees','min_samples_leaf':'minimum leaf size','feature_scale':'candidate-feature multiplier','max_samples':'sampling fraction','width':'Hidden width','embedding_dim':'embedding cap','dropout':'dropout','lr':'learning rate','epochs':'epochs','gru_hidden':'Match GRU width','views_hidden':'View GRU width'}
    rows=[]
    for filename,model,groups in [('modele_drzewa_gam.py','GAM',['knots','smooth','ridge']),('modele_drzewa_gam.py','CatBoost',['iterations','depth','learning_rate','l2_leaf_reg']),('modele_drzewa_gam.py','Random forest',['n_estimators','min_samples_leaf','feature_scale','max_samples']),('siec_wyceny.py','MLP',['width','embedding_dim','dropout','lr','epochs']),('siec_wyceny.py','Match sequence',['gru_hidden']),('siec_gru_odslon.py','View sequence',['views_hidden'])]:
        params={}
        for call in ast.walk(ast.parse((frozen/filename).read_text())):
            if not isinstance(call,ast.Call) or not isinstance(call.func,ast.Attribute) or not call.func.attr.startswith('suggest_'):continue
            key,*args=map(ast.literal_eval,call.args)
            opts={kw.arg:ast.literal_eval(kw.value) for kw in call.keywords}
            value=', '.join(map(str,args[0])) if isinstance(args[0],list) else '--'.join(f'{v:g}' for v in args)
            if 'step' in opts:value+=f" (step {opts['step']})"
            if opts.get('log'):value+=' (log)'
            params[key]=descr[key]+' '+value
        rows.append(row(model,', '.join(params[k] for k in groups)+'.'))
    return '\n'.join([r'\begin{tabularx}{\linewidth}{@{}lX@{}}',r'\toprule',row('Model component','Search domain'),r'\midrule',*rows,r'\bottomrule',r'\end{tabularx}'])+'\n'


def entry_quantities(entries):
    """Use positive amounts for reductions on new entries and increases on carry-forwards."""
    quantities={}
    for z in entries.itertuples():
        prefix=('Out' if z.role=='pole' else 'GK')+('NewEntry' if z.endpoint=='new_entry' else 'Carry')
        amounts=(z.gain_eur,z.lower_eur,z.upper_eur) if z.endpoint=='new_entry' else (-z.gain_eur,-z.upper_eur,-z.lower_eur)
        quantities[prefix+'N']=z.n
        quantities[prefix+'MAE']=f'{z.tm_fifa_statsbomb_mae_eur/1000:,.1f}'
        tag='Gain' if z.endpoint=='new_entry' else 'Cost'
        for suffix,amount in zip((tag,'Low','High'),amounts):
            quantities[prefix+suffix]=f'{amount/1000:.1f}'
    return quantities


def build(root, full):
    n,c,s,_,select,pairs,fees,checks,series=analyse(root,full)
    out={}
    files=root/NEW
    panel=root/'Proba/po_pobraniu'
    source=pd.read_csv(panel/'statsbomb_pokrycie_wystepow.csv')
    n['Matches']=int(source.found_matches.sum())
    assert source.expected_matches.equals(source.found_matches)
    n['Competitions']=source.competition_id.nunique()
    n['Seasons']=len(source.drop_duplicates(['competition_id','season_id']))
    n['LastQuote']=pd.Timestamp(pd.read_csv(root/'Transfermarkt/indeks/wyceny_wedlug_zrodla.csv').max_date.max()).strftime('%d %B %Y').lstrip('0')
    n['JuneOut']=len(series['rok_urazy','pole'])
    n['JuneGK']=len(series['rok_urazy','bramka'])
    n['WikiShare']=100*n['CompleteWiki']/n['N']
    n['LevelShare']=100*n['Known']/n['N']
    trials=pd.read_csv(files/'porownanie_440/metryki.csv')
    seen=trials.query("proba=='wszystkie' and scenariusz=='uzupelnione'")
    n['Configurations']=len(seen)
    assert seen.proby.nunique()==1 and seen.seed_optuna.nunique()==1
    n['Trials']=int(seen.proby.iloc[0])
    n['Seed']=int(seen.seed_optuna.iloc[0])
    n['Boot']=DRAWS
    n['CIlevel']=95
    n['WikiDays']=112
    n['EventDays']=180
    n['YearDays']=365
    frozen=next((files/'kod').glob('*/sha256.json'))
    hashes=read_json(frozen)
    for f,digest in hashes.items():
        assert hashlib.sha256((frozen.parent/f).read_bytes()).hexdigest()==digest
    code=frozen.parent/'scripts'
    assert '112' in (code/'siec_gru_odslon.py').read_text() and 'timedelta(days=364)' in (code/'wystepy_kadry_365.py').read_text()
    n['FormerCaps']=int(read_json(files/'dane/wydanie.json')['pokrycie']['poprzednio_dodatni'])
    age=pd.read_csv(panel/'panel_polroczny.csv.gz',usecols=KEY+['status','fifa_wiek_dni','mecze_sb','tm_eur_t','tm_eur_h'])
    n['Candidate']=len(age)
    n['ValidTM']=int((age.tm_eur_t.gt(0) & age.tm_eur_h.gt(0)).sum())
    age=age[age.status.eq('włączony')].set_index(KEY,verify_integrity=True)
    assert age.fifa_wiek_dni.between(0,n['YearDays']).all() and age.mecze_sb.ge(1).all()
    rows=[]
    date_labels={}
    for role in ROLES:
        ds=c[CASE,role]; df=pd.concat(ds.values())
        assert df.index.is_unique and df.index.isin(age.index).all()
        ages=[]
        for split,part in ds.items():
            xx=pd.read_csv(files/'dane'/CASE/'zbiory'/role/split/'X_tm.csv.gz',usecols=KEY+['tm_wiek']).set_index(KEY,verify_integrity=True).sort_index()
            assert xx.index.equals(part.index)
            ages.extend(xx.tm_wiek.tolist())
            dates=sorted(part.index.get_level_values('t').unique())
            assert role=='pole' or date_labels[split]==dates
            date_labels[split]=dates
        rows.append([len(df),df.index.get_level_values('tm_id').nunique(),*[len(v) for v in ds.values()], np.nanmedian(ages),df.tm_eur_t.median()/1e6,100*df.tm_eur_t.eq(df.tm_eur_h).mean(),100*df.tm_wpis_w_polroczu_h.eq(0).mean()])
    assert sum(r[0] for r in rows)==n['N'] and len(age)==n['N']
    desc=['Player--origin observations','Distinct players','Training observations','Validation observations','Test observations','Median age (years)','Median origin value (EUR million)','Equal origin and endpoint amounts (\\%)','Carried endpoint quotations (\\%)']
    n.update(OutTestRows=int(rows[0][4]),GKTestRows=int(rows[1][4]))
    out['sample.tex']=table('lrr',['Measure',*ROLE.values()],[row(label,*[(f'{x:,.0f}' if i<5 else f'{x:.{2 if i==6 else 1}f}') for x in values]) for i,(label,values) in enumerate(zip(desc,zip(*rows)))])
    for key,split in [('Train','uczacy'),('Val','walidacyjny'),('Test','testowy')]:
        for tag,date in [('First',min(date_labels[split])),('Last',max(date_labels[split]))]:
            n[key+tag]=pd.Timestamp(date).strftime('%B %Y')
    n['LastEndpoint']=pd.Timestamp(c[CASE,'pole']['testowy'].h.max()).strftime('%B %Y')
    from primary_results import comparison
    catalog, primary, ci, entries, dated_entries = comparison(root, c)
    out['source-by-entry.csv'] = entries.to_csv(index=False)
    n.update(entry_quantities(entries))
    ea=primary.query("role=='pole' and source=='tm_fifa'").iloc[0]
    n['EventsGainPct']=-100*ci['pole']['Events | EA'][0]/ea.mae_eur
    for role, prefix in [('pole', 'Out'), ('bramka', 'GK')]:
        for split, label in [('walidacyjny', 'Valid'), ('testowy', 'Test')]:
            fresh = c[CASE, role][split].tm_wpis_w_polroczu_h
            assert fresh.isin([0, 1]).all()
            n[prefix + 'Carry' + label + 'Pct'] = 100 * fresh.eq(0).mean()
    outfield = entries.loc[entries.role.eq('pole')]
    pooled_gain = np.average(outfield.gain_eur, weights=outfield.n)
    np.testing.assert_allclose(pooled_gain, -ci['pole']['Events | EA'][0])
    n['OutPooledGainK'] = pooled_gain / 1000
    out['primary-validation.csv'] = catalog.to_csv(index=False)
    out['primary-scores.csv'] = primary.to_csv(index=False)
    names = {**MODEL, 'mixture_tabular':'Mixture (tabular)', 'mixture_views':'Mixture + views',
             'mixture_matches':'Mixture + matches', 'mixture_both':'Mixture + both GRUs'}
    lines=[]
    for role in ROLES:
        part=primary.loc[primary.role.eq(role)]
        minima=part[METRICS[:3]].min().to_numpy()
        lines.append(r'\multicolumn{6}{@{}l}{\itshape '+ROLE[role]+r'} \\')
        for z in part.itertuples():
            model=names[z.model]+(' (L)' if z.mask=='lasso' else ' (F)') if z.source!='persistence' else '---'
            values=(z.mae_eur,z.rmse_eur,z.mape_proc)
            cells=(f'{values[0]/1e6:.3f}',f'{values[1]/1e6:.3f}',f'{values[2]:.2f}')
            lines.append(row(LABELS[z.source],model,f'{z.val:.5f}',*[r'\textbf{'+a+'}' if x==mn else a for a,x,mn in zip(cells,values,minima)]))
        lines.append(r'\addlinespace')
    out['scores.tex']=table('llrrrr',['Inputs','Selected model',r'Val. log MAE $\downarrow$',r'MAE $\downarrow$',r'RMSE $\downarrow$',r'MAPE $\downarrow$'],lines[:-1])
    # Select each family's regime by validation loss among all-source fits.
    family = seen.query('badanie==@CASE and wariant=="tm_fifa_statsbomb"').copy()
    family['priority']=family.wejscie.ne('pelne').astype(int)
    family=family.sort_values(['mae_log_walidacja','priority']).drop_duplicates(['grupa','metoda'])
    lines=[]
    for method in ('gam','catboost','rf','mlp','mlp_gru','mlp_gru_mecze_odslony'):
        cells=[]
        for role in ROLES:
            sub=family[family.grupa.eq(role)]
            d=sub.set_index('metoda').loc[method]
            v=f'{d.mae_eur/1e6:.3f}'
            if d.mae_eur==sub.mae_eur.min(): v=r'\textbf{'+v+'}'
            cells += ['L' if d.wejscie=='lasso' else 'F',v]
        lines.append(row(MODEL[method],*cells))
    out['families.tex']=table('lcrcr',['Model','Outfield inputs',r'MAE $\downarrow$','GK inputs',r'MAE $\downarrow$'],lines)
    out['sources.pdf']=forest(ci)
    out['source-contrasts.csv']=pd.DataFrame([(role,label,*v) for role,d in ci.items() for label,v in d.items()],columns=['role','contrast','estimate_EUR','lower_EUR','upper_EUR']).to_csv(index=False)
    out['horizons.pdf'],hor=horizon(series)
    out['horizons.csv']=hor.to_csv(index=False)
    lines=[]
    for role in ROLES:
        test=c[CASE,role]['testowy']
        g=pairs.query("badanie==@CASE and wybor=='globalny' and proba=='wszystkie' and grupa==@role").set_index('wariant')
        # Check each published paired interval against the two individual forecast files.
        selboth=pd.read_csv(files/'porownanie_440/wybor_walidacyjny.csv').query("badanie==@CASE and wybor=='globalny' and proba=='wszystkie' and grupa==@role")
        from analyse import forecast, losses
        ds=[]
        for v in SOURCES:
            gr=selboth[selboth.wariant.eq(v)].set_index('scenariusz',drop=False)
            loss=[losses(test,forecast(root/name,gr.loc[arm],test)[0])[:,0] for name,arm in [(OLD,'dotychczasowe'),(NEW,'uzupelnione')]]
            ds.append(loss[1]-loss[0])
        vals=intervals(test.index.get_level_values('tm_id'),np.column_stack(ds))
        np.testing.assert_allclose(vals,g.loc[list(SOURCES),['delta_mae_eur','dol_95_mae_eur','gora_95_mae_eur']],rtol=1e-8,atol=.00001)
        for v,(est,lo,hi) in zip(SOURCES,vals):
            cells=[f'{x/1e3:.1f}' if abs(x)>.05 else '0.0' for x in (est,lo,hi)]
            if lo>0 or hi<0:cells[0]=r'\textbf{'+cells[0]+'}'
            lines.append(row(ROLE[role] if v=='tm' else '',LABELS[v],*cells))
        lines.append(r'\addlinespace')
    out['internationals.tex']=table('llrrr',['Group','Inputs',r'$\Delta$MAE $\downarrow$','Lower limit','Upper limit'],lines[:-1])
    scenarios={'polrocze_tm':'Original injuries, six months',CASE:'Augmented injuries, six months','polrocze_urazy_historia':'Augmented injuries and revision count, six months','rok_tm':'Original injuries, one year','rok_urazy':'Augmented injuries, one year'}
    lines=[]
    for case,label in scenarios.items():
        cells=[]
        for role in ROLES:
            value=s[case,role,SOURCES[-1],'wszystkie'][0]
            horizon_min=min(s[c,role,SOURCES[-1],'wszystkie'][0] for c in scenarios if c.split('_')[0]==case.split('_')[0])
            cell=f'{value/1e6:.3f}'
            cells.append(r'\textbf{'+cell+'}' if value==horizon_min else cell)
        lines.append(row(label,*cells))
    out['sensitivity.tex']=table('lrr',['History and horizon',r'Outfield $\downarrow$',r'Goalkeepers $\downarrow$'],lines)
    examples=pd.read_csv(root/'Eksperyment_100/transfery/rozszerzone_100/przyklady.csv')
    n['PreWins']=int(((fees.tm_pre_eur-fees.fee_eur).abs()-(fees.forecast-fees.fee_eur).abs()).round(2).gt(0).sum())
    n['FeeModel']=(fees.forecast-fees.fee_eur).abs().mean()/1e6
    gains=(fees.tm_eur_t-fees.fee_eur).abs()-(fees.forecast-fees.fee_eur).abs()
    est,lo,hi=intervals(fees.tm_id,gains.to_numpy()[:,None])[0]/1e6
    np.testing.assert_allclose(est,n['FeeGain'])
    n['FeeLow'],n['FeeHigh']=lo,hi
    n['FeeBase']=(fees.tm_eur_t-fees.fee_eur).abs().mean()/1e6
    est,lo,hi=ci['pole']['Events']/1000
    n.update(OutGain=-est,OutLow=-hi,OutHigh=-lo)
    from details import extended
    est,lo,hi=ci['pole']['Events | EA']/1000
    n.update(OutEventsGivenEAGain=-est,OutEventsGivenEALow=-hi,OutEventsGivenEAHigh=-lo)
    out.update(extended(root,fees,examples,n,row,table,vector,LABELS,MODEL,family))
    from threshold_mlp import exhibits as threshold_exhibits
    out.update(threshold_exhibits(root,c,row,LABELS))
    thresholds=pd.read_csv(io.StringIO(out['threshold-contrasts.csv']))
    for z in thresholds.query("source=='tm_fifa_statsbomb' and reference=='mixture'").itertuples():
        prefix=('Out' if z.role=='pole' else 'GK')+'MixOverThreshold'
        for suffix,amount in [('',z.threshold_minus_reference_mae),('Low',z.lower_eur),('High',z.upper_eur)]:
            n[prefix+suffix]=f'{amount/1000:.1f}'
    from winner_importance import exhibits as winner_importance_exhibits
    out.update(winner_importance_exhibits(root,primary))
    shuffles=pd.read_csv(io.StringIO(out['importance-permutations.csv']))
    for role,key in [('pole','OutEventFirst'),('bramka','GKEventFirst')]:
        values=shuffles.loc[shuffles.role.eq(role)].pivot(index='repeat',columns='group',values='delta_log_mae')
        n[key]=int(values['Match events'].gt(values.drop(columns='Match events').max(axis=1)).sum())
    from direction_results import exhibits as direction_exhibits
    dated_heads, direction_tables = direction_exhibits(root,c,select,n,row,table,LABELS)
    out.update(direction_tables)
    from dated_results import exhibits as dated_exhibits
    out.update(dated_exhibits(dated_entries,dated_heads,fees,n,row,table))
    from sequence_results import exhibits as recurrent_exhibits
    out.update(recurrent_exhibits(root,n,row,table,LABELS))
    from ensemble_results import exhibits as ensemble_exhibits
    out.update(ensemble_exhibits(root,n,row,LABELS))
    out['search.tex']=search_table(code)
    out['numbers.tex']=''.join(r'\newcommand{\val'+key+'}{'+(value if isinstance(value,str) else f'{value:.2f}' if key in ('FeeGain','FeeModel','FeeLow','FeeHigh','FeeBase') else f'{value:.1f}' if isinstance(value,(float,np.floating)) else f'{value:,}')+'}\n' for key,value in n.items())
    # Typeset numeric signs without touching dates, text hyphens, missing entries or TeX commands.
    for key in list(out):
        if key.endswith('.tex'):
            out[key]=re.sub(r'(?<![\w$-])-(?=\d)',r'$-$',out[key])
    from revision_plots import statistical_figures
    out.update(statistical_figures(out))
    return out,checks


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--check',action='store_true',help='Verify all archived scores and compare regenerated exhibits byte for byte.')
    parser.add_argument('--out', required=True, type=Path)
    args=parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    outputs,checks=build(args.root,args.check)
    for name,value in outputs.items():
        data=value if isinstance(value,bytes) else value.encode()
        path=args.out/name
        if args.check:
            if path.read_bytes()!=data: raise ValueError(f'Exhibit differs from its source: {name}')
        else:path.write_bytes(data)
    print(f'{len(outputs)} reproducible exhibits and data files. {checks} forecast-summary metrics independently checked.')
