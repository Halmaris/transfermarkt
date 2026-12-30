"""Regenerate the manuscript tables and figures from the archived study data and forecasts."""

import argparse
import ast
import hashlib
import io
import os
import re
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch

sys.path.insert(0, str(Path(__file__).resolve().parent / 'code'))

from evaluation import CASE, DRAWS, KEY, METRICS, NEW, OLD, ROLES, SEED, SOURCES, analyse, intervals, read_json
from interpretation import GROUPS, IMPORTANCE_REPEATS, family

# Render audited R/ggplot2 data through tikzDevice and pdfLaTeX.

NAMES=('sources','horizons','importance','fee-scatter','local-shap','learning','calibration','scouting-gains','scouting-youth')

def statistical_figures(out):
    here=Path(__file__).resolve().parent
    with TemporaryDirectory() as tmp:
        folder=Path(tmp)
        # The optional portraits do not affect any plotted values.
        for filename in ('diomande.jpg', 'froholdt.jpg', 'szymanski.jpg', 'chevalier.jpg'):
            for photo in (here/'artykul/figures'/filename, here/'data'/filename):
                if photo.is_file():
                    (folder/filename).write_bytes(photo.read_bytes())
                    break
        for key in ('source-contrasts','horizons','importance','fee-points','local-shap','learning','calibration','scouting-counts','scouting-rankings','scouting-rank-contrasts','youth-shortlist'):
            (folder/(key+'.csv')).write_text(out[key+'.csv'])
        env=os.environ.copy()
        env.update(PATH='/Library/TeX/texbin:'+env['PATH'],SOURCE_DATE_EPOCH='946684800',FORCE_SOURCE_DATE='1')
        p=subprocess.run(['Rscript','--vanilla',str(here/'04_tables_figures.R'),'--manuscript-plots',tmp],env=env,capture_output=True,text=True,cwd=tmp)
        if p.returncode:raise RuntimeError((p.stdout+p.stderr)[-4500:])
        figures = {key+'.pdf': (folder/(key+'.pdf')).read_bytes() for key in NAMES}
        for name in ('scouting.tex', 'scouting-rankings.tex'):
            figures[name] = (folder/name).read_text()
        return figures


# Generate the literature, fitted-model, interpretation and transfer exhibits.


DETAILS = 'Interpretacja_polrocze_kadra365'
EXAMPLES = ['Quotation age, prior changes and peak', 'Age, country of birth, club, league, position',
            'Minutes, starts, goals and assists', 'Onsets, recency, duration and return status',
            'Expiry date and remaining duration', 'Page views, coverage and language editions',
            'Level, competitive and friendly caps', 'Overall, potential and technical attributes',
            'Minutes, shot quality, progression, action value']


def architecture(vector):
    import matplotlib as mpl
    mpl.rcParams.update({'text.usetex':True,'font.family':'serif'})
    fig,ax=plt.subplots(figsize=(6.55,4.0))
    fig.subplots_adjust(left=.01,right=.99,top=.99,bottom=.01)
    ax.set(xlim=(0,12),ylim=(0,7.45));ax.axis('off')
    def box(x,y,w,h,title,body,colour):
        patch=FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.035,rounding_size=0.09',fc='#F9FBFD',ec=colour,lw=1,zorder=2)
        ax.add_patch(patch)
        ax.text(x+w/2,y+h*.74,title,ha='center',va='center',size=8.15,color=colour)
        ax.text(x+w/2,y+h*.32,body.replace('→',r'$\rightarrow$'),ha='center',va='center',size=7.35,linespacing=1.12,color='#182C43')
        return patch,(x+w/2,y+h/2)
    def arrow(source,target):
        first,a=source
        last,b=target
        ax.annotate('',b,a,zorder=1,arrowprops=dict(arrowstyle='-|>',lw=1,color='#435466',
                    patchA=first,patchB=last,shrinkA=1.6,shrinkB=1.6,mutation_scale=8))
    blue,orange,teal='#15559B','#B84B00','#00756E'
    inputs=[]; encoders=[]
    for x,title,body,col in [(.2,'Tabular profile','Standardised fields + masks\nCategory embeddings',blue),(4.2,'Match history','Chronological match vectors\nVariable sequence length',orange),(8.2,'Daily attention','Log views + observed flag\n112 consecutive days',teal)]:
        inputs.append(box(x,6.32,3.6,.95,title,body,col))
    encoders.append(box(.2,4.82,3.6,1.12,'Tabular encoder',r'Dense($w$) → ReLU → Dropout'+'\n'+r'Dense($w$) → ReLU',blue))
    encoders.append(box(4.2,4.82,3.6,1.12,'Optional match GRU',r'Hidden width $g$'+'\nLast match state',orange))
    encoders.append(box(8.2,4.82,3.6,1.12,'Optional views GRU',r'Hidden width $k$'+'\nFinal state + availability flag',teal))
    joined=box(2.1,3.42,7.8,.94,'Concatenation','Tabular state and available sequence representations',blue)
    hidden=box(3.05,2.14,5.9,.9,'Hidden layer',r'Dense($w/2$) → ReLU → Dropout',blue)
    scalar=box(.18,.12,4.6,1.54,'Scalar MLP',r'Linear(1) → predicted log change $\widehat Y$'+'\n'+r'With cutoff, return zero if $|\widehat Y|\leq\tau$',teal)
    mixture=box(5.03,.12,6.78,1.54,'Distributional MLP','Linear(7) → three logits, two locations, two log scales\n'+r'Softmax of logits → $p_-,\,p_{\rm stay},\,p_+$'+'\n'+r'Median is zero if $p_-\leq 1/2$ and $p_+\leq 1/2$',blue)
    for entry,encoder in zip(inputs,encoders):
        arrow(entry,encoder)
        arrow(encoder,joined)
    arrow(joined,hidden)
    for head in (scalar,mixture):
        arrow(hidden,head)
    result=vector(fig)
    mpl.rcParams.update({'text.usetex':False,'font.family':'DejaVu Sans'})
    return result


def literature(row):
    # N refers to the test sample only when explicitly marked. Scale follows the original target.
    studies = [
        ('muller2017', 'TM, WhoScored, web attention', '845 fees, test', 'Fee, EUR m', '3.36', '6.00', '---', '---'),
        ('alasadi2022', 'FIFA', '17,980 players', 'Game value', '---', '1.64', '0.950', '---'),
        ('aydemir2022', 'TM, Wyscout, Google Trends', '317 of 3,317 test fees', 'Upper fee band, EUR m', '---', '8.65', '---', '---'),
        ('poli2022', 'CIES transfer records', '409 fees per test fold', 'Log fee', '---', '---', r'$0.828$--$0.875^{a}$', '---'),
        ('yang2024', 'TM, price index', '4,149 pre-pandemic fees', 'Log real fee', '---', '0.86', '0.670', '---'),
        ('baouan2025', 'TM, Wyscout', '1,227--4,112 players per role', 'Future log TM level', '---', '---', r'$0.528$--$0.615^{b}$', '---'),
        ('vanarem2025', 'SciSports', '413,177 player--dates', 'Annual value change, EUR~m', r'$\approx 0.44$', r'$\approx 1.7$', '---', '---'),
        ('fotache2026', 'TM, FBref', '14,211 player--seasons', r'TM level, $\sqrt{\text{EUR m}}$', '---', '0.9636', '0.733', '---'),
        ('li2026', 'TM, FIFA, FBref', '831 transfers', 'Log fee in GBP', '---', '0.717', '0.695', '---'),
        ('wang2026', 'TM, Opta, StatsBomb', '3,709 records, test', 'Future TM level, EUR m', '1.67', '2.94', '0.949', '8.73')]
    rows = [row(r'\citet{' + key + r'} (\begin{NoHyper}\citeyear{' + key + r'}\end{NoHyper})', *cells) for key, *cells in studies]
    return '\n'.join([r'\fontsize{7.5}{9.3}\selectfont\setlength{\tabcolsep}{2pt}',
        r'\renewcommand{\tabularxcolumn}[1]{m{#1}}',
        r'\begin{tabularx}{\linewidth}{@{}l>{\raggedright\arraybackslash}m{1.94cm}>{\raggedright\arraybackslash}m{2.18cm}>{\raggedright\arraybackslash}Xrrrr@{}}', r'\toprule',
        row('Study', 'Sources', 'Sample', 'Target / scale', 'MAE', 'RMSE', r'$R^2$', 'MAPE'), r'\midrule', '\n\\midrule[0.22pt]\n'.join(rows), r'\bottomrule', r'\end{tabularx}',
        r'\par\smallskip\raggedright CIES = International Centre for Sports Studies. EUR m = millions of euros. GBP = pounds sterling. A dash denotes an unlisted score. $^{a}$Adjusted $R^2$ across five test folds. $^{b}$Random forest across eight roles in the authors\textquotesingle{} open manuscript, Table~2. Approximate errors are read from van Arem et al., Figure~8. The separate software benchmark of \citet{regalado2026} uses 476,306 eligible valuation pairs (test log-change MAE 0.1970, $R^2=0.205$).']) + '\n'


def extended(root,fees,shortlist,n,row,table,vector,labels,models,validation_by_model):
    exp=root/NEW;dest=root/DETAILS
    out={'literature.tex':literature(row),'network.pdf':architecture(vector)}
    mask=pd.read_csv(exp/CASE/'selekcja_lasso/maska_cech.csv')
    mask['family']=mask.cecha.map(family)
    assert not mask.duplicated(['grupa','wariant','etap','cecha']).any()
    out['lasso-fields.csv']=mask.to_csv(index=False)
    m=mask.query("etap=='koncowy' and wariant=='tm_fifa_statsbomb'").groupby(['family','grupa']).wybrana.agg(['sum','size'])
    for role,tag in [('pole','Out'),('bramka','GK')]:
        group_mask=m.xs(role,level='grupa')
        n[tag+'Kept']=int(group_mask['sum'].sum())
        n[tag+'Offered']=int(group_mask['size'].sum())
    n['FeeScreen']=len(pd.read_csv(root/'Eksperyment_100/transfery/rozszerzone_100/screening.csv.gz',usecols=['tm_id']))
    rows=[]
    for group,example in zip(GROUPS,EXAMPLES):
        def counts(role):
            a=m.loc[group,role];return f'{a["sum"]}/{a["size"]}'
        rows.append(row(group,example,counts('pole'),counts('bramka')))
    out['fields.tex']='\n'.join([r'\begin{tabularx}{\linewidth}{@{}lXrr@{}}',r'\toprule',row('Feature group','Examples','Outfield','GK'),r'\midrule',*rows,r'\bottomrule',r'\end{tabularx}'])+'\n'
    profiles=[];explanations=[];individual=[];chosen=[];struct=[]
    for f in sorted(dest.glob('*/*/*/*/run.json')):
        d=read_json(f);role,source=d['role'],d['source'];params=d['params']
        assert d['max_prediction_difference']<5e-6
        profiles.append({k:v for k,v in d.items() if k!='params'})
        if source==SOURCES[-1] and d['method'] in ['gam','catboost','rf']:
            keys={'gam':['knots','smooth','ridge'],'catboost':['iterations','depth','learning_rate','l2_leaf_reg'],'rf':['n_estimators','min_samples_leaf','feature_scale','max_samples']}[d['method']]
            values=', '.join(f'{params[k]:.5g}' for k in keys)
            struct.append((d['method'],role,values))
        if not d['winner']:continue
        fields=pd.read_csv(f.parent/'field_importance.csv').set_index('field')
        design=read_json(f.parent/'importance-design.json')
        assert design=={'permutations':IMPORTANCE_REPEATS,'field_shap_orders':IMPORTANCE_REPEATS}
        shuffles=pd.read_csv(f.parent/'field_permutations.csv',index_col='repeat')
        np.testing.assert_array_equal(shuffles.index,np.arange(IMPORTANCE_REPEATS))
        np.testing.assert_array_equal(shuffles.columns,fields.index)
        np.testing.assert_allclose(shuffles.mean(),fields.delta_log_mae,rtol=0,atol=1e-12)
        phi=pd.read_csv(f.parent/'field_local.csv')
        assert phi.origin.value_counts().eq(32).all() and len(phi)==64
        np.testing.assert_allclose(phi[list(fields.index)].abs().mean(),fields.mean_abs_shap,atol=1e-10)
        np.testing.assert_allclose(phi[list(fields.index)].sum(axis=1)+phi.reference,phi.forecast,atol=2e-6)
        individual+=fields.reset_index().assign(role=role,source=source).to_dict('records')
        side='L' if d['regime']=='lasso' else 'F'
        chosen.append((role,source,row('Outfield' if role=='pole' else 'GK',labels[source],side,params['width'],params['embedding_dim'],f"{params['dropout']:.3f}",f"{params['lr']:.5f}",params['epochs'],params.get('views_hidden','---'))))
        perm=pd.read_csv(f.parent/'permutations.csv')
        loc=pd.read_csv(f.parent/'shap_local.csv')
        sm=pd.read_csv(f.parent/'shap_summary.csv').set_index('group')
        group=list(sm.index)
        np.testing.assert_allclose(loc[group].sum(axis=1)+loc.reference,loc.forecast,atol=2e-6)
        np.testing.assert_allclose(loc[group].abs().mean(),sm.mean_abs_shap,atol=1e-10)
        assert loc.origin.value_counts().eq(64).all() and len(loc)==128
        assert not perm.duplicated(['group','repeat']).any() and set(group)==set(perm.group)
        assert set(perm['repeat'])==set(range(IMPORTANCE_REPEATS)) and perm.groupby('group').size().eq(IMPORTANCE_REPEATS).all()
        sm['delta_log_mae']=perm.groupby('group').delta_log_mae.mean()
        explanations+=sm.reset_index().assign(role=role,source=source).to_dict('records')
    profiles=pd.DataFrame(profiles);xp=pd.DataFrame(explanations)
    assert len(profiles)==18 and len(chosen)==8
    n.update(Repeats=IMPORTANCE_REPEATS,ShapRows=128,ShapBack=32)
    out['execution-profiles.csv']=profiles.to_csv(index=False)
    individual=pd.DataFrame(individual)
    out['field-importance.csv']=individual.to_csv(index=False)
    n.update(FieldPermN=512,FieldShapN=64,FieldPaths=IMPORTANCE_REPEATS,FieldPairs=IMPORTANCE_REPEATS//2)
    names={'tm_liga':'League','sb_gk_conceded_180':'Goals conceded (previous 180 days)','tm_wiek':'Player age','fifa_overall':'Overall EA rating','tm_zmiana_log_6m':'Previous six-month log change','tm_maks_wycena_eur':'Previous peak quotation','sb_goals_np_180':'Non-penalty goals','sb_days_since_match':'Days since last match','tm_wycena_eur_t':'Origin quotation'}
    rank=[]
    for role in ROLES:
        a=individual.query('role==@role and source=="tm_fifa_statsbomb"')
        for d in a.nlargest(3,'delta_log_mae').itertuples():
            field=names.get(d.field,d.field.replace('_',' '))
            rank.append(row('Outfield' if role=='pole' else 'GK',field,f'{d.delta_log_mae:.4f}',f'{d.mean_abs_shap:.4f}'))
    out['top-fields.tex']=table('llrr',['Role','Field','Permutation loss','Mean absolute SHAP'],rank)
    out['importance-scalar.csv']=xp.to_csv(index=False)
    opts={'gam':'Knots, smoothness, ridge','catboost':'Trees, depth, rate, leaf penalty','rf':'Trees, min. leaf, feature multiplier, fraction'}
    ordered={(m,r):v for m,r,v in struct}
    rows=[row(models[m],opts[m],ordered[m,'pole'],ordered[m,'bramka']) for m in opts]
    out['chosen-families.tex']='\n'.join([r'\begin{tabularx}{\linewidth}{@{}lXll@{}}',r'\toprule',row('Model','Parameters in order','Outfield','Goalkeepers'),r'\midrule',*rows,r'\bottomrule',r'\end{tabularx}'])+'\n'
    out['chosen.tex']=table('llcrrrrrr',['Role','Inputs','Mask','$w$','Emb.','Dropout','Rate','Epochs','GRU'],[r for g,s,r in sorted(chosen,key=lambda v:(ROLES.index(v[0]),SOURCES.index(v[1])))])
    result=[]
    for d in pd.read_csv(exp/'porownanie_440/metryki.csv').query("scenariusz=='uzupelnione' and proba=='wszystkie'").itertuples():
        folder='porownanie_gru_odslon' if d.metoda.endswith('_odslony') else 'porownanie'
        p=read_json(exp/d.badanie/folder/d.grupa/d.wariant/d.metoda/d.wejscie/'parametry.json')
        assert p['indeks_proby']==d.indeks_proby and abs(p['mae_log_walidacja']-d.mae_log_walidacja)<1e-9
        result.append(dict(scenario=d.badanie,role=d.grupa,source=d.wariant,model=d.metoda,regime=d.wejscie,trial=d.indeks_proby,validation_log_mae=d.mae_log_walidacja,**p['wybrane']))
    assert len(result)==440
    out['optuna-winners.csv']=pd.DataFrame(result).to_csv(index=False)
    rows=[]
    for model in ['gam','catboost','rf','mlp','mlp_gru','mlp_gru_mecze_odslony']:
        cells=[]
        for role in ROLES:
            z=profiles[(profiles['role']==role)&(profiles.source==SOURCES[-1])&(profiles.method==model)].iloc[0]
            count=z.parameters if model.startswith('mlp') else z['size']
            ms=z.predict_s*1000
            cells.extend([f'{count:,.0f}',f'{z.fit_s:.3f}',f'{ms:.3f}'])
        rows.append(row(models[model],*cells))
    out['times.tex']=table('lrrrrrr',['Model','Outfield size','Fit (s)','Pred. (ms)','GK size','Fit (s)','Pred. (ms)'],rows)
    # Pair costs with the test MAE of the identical validation-selected fit.
    scores=validation_by_model.set_index(['grupa','metoda'],verify_integrity=True)
    chosen_profiles=profiles.loc[profiles.source.eq(SOURCES[-1])].set_index(['role','method'],verify_integrity=True)
    comparison=[]
    for role in ROLES:
        group=chosen_profiles.xs(role)
        score=scores.loc[role].loc[group.index]
        np.testing.assert_array_equal(group.regime,score.wejscie)
        for method in ('gam','catboost','rf','mlp','mlp_gru','mlp_gru_mecze_odslony'):
            z=group.loc[method]
            size=z.parameters if method.startswith('mlp') else z['size']
            err=score.loc[method,'mae_eur']
            comparison.append(dict(role=role, model=models[method], inputs='lasso' if z.regime=='lasso' else 'full',
                                   size=int(size), fit_s=z.fit_s, predict_ms=1000*z.predict_s, mae_eur=err))
    out['model-profiles.csv'] = pd.DataFrame(comparison).to_csv(index=False)
    from evaluation import named
    ex=named(root,fees)
    n['PreDiff']=int(fees.tm_pre_eur.ne(fees.tm_eur_t).sum())
    n['FeePeople']=str(fees.tm_id.nunique())
    n['FeeArchive']=str(fees.fee_origin.eq('TM archive').sum())
    n['FeeSourced']=str(fees.fee_origin.ne('TM archive').sum())
    n['FeeAdded']=str(len(pd.read_csv(Path(__file__).resolve().parent/'data/additional_fees.csv')))
    n['FeeTies']=str(((fees.tm_eur_t-fees.fee_eur).abs()-(fees.forecast-fees.fee_eur).abs()).round(2).eq(0).sum())
    n['FeeWorse']=str(len(fees)-n['FeeWins']-int(n['FeeTies']))
    assert ex.tm_pre_eur.eq(ex.tm_eur_t).all()
    country={'Türkiye':'TUR','Ecuador':'ECU','Spain':'ESP','France':'FRA','Denmark':'DNK','Netherlands':'NLD',"Cote d'Ivoire":'CIV','Poland':'POL','Austria':'AUT','Guinea-Bissau':'GNB'}
    clubs={'RSC Anderlecht':'Anderlecht','LOSC Lille':'Lille','FC Copenhagen':'Copenhagen','Stade Rennais':'Rennes','Fenerbahce':'Fenerbahçe'}
    rows=[]
    club_countries = {
        'Benfica':'PRT', 'Fenerbahçe':'TUR', 'Anderlecht':'BEL', 'Sunderland':'GBR',
        'Real Madrid':'ESP', 'Lille':'FRA', 'Paris SG':'FRA', 'SC Braga':'PRT',
        'Al-Ittihad':'SAU', 'Copenhagen':'DNK', 'FC Porto':'PRT', 'Ajax':'NLD',
        'Chelsea':'GBR', 'Union SG':'BEL', 'Monaco':'MCO', 'Galatasaray':'TUR', 'Rennes':'FRA'}
    def club_label(name):
        club = clubs.get(name, name)
        return club + ' (' + club_countries[club] + ')'
    for i,d in enumerate(ex.itertuples(),1):
        prices=[f'{v/1e6:.2f}' for v in (d.tm_eur_t,d.forecast,d.fee_eur,d.tm_eur_h)]
        errors=[abs(v-d.fee_eur) for v in (d.tm_eur_t,d.forecast)]
        if np.round(errors[0]-errors[1],2)!=0:
            j=int(np.argmin(errors));prices[j]=r'\textbf{'+prices[j]+'}'
        rows.append(row(i,d.short+' ('+country[d.tm_kraj_urodzenia]+')',d.age,club_label(d.from_team_name),club_label(d.to_team_name),*prices))
    out['fees.tex']=table('rlrllrrrr',['No.','Player (birth)','Age','From','To','Start','Model','Fee','End'],rows)
    disp=ex[['tm_id','t','short','tm_kraj_urodzenia','age','fee_source','deal_source']].copy()
    disp['number']=range(1,len(disp)+1)
    out['case-sources.csv']=disp.to_csv(index=False)
    allpoints=fees[['tm_id','t','transfer_date','role','tm_eur_t','tm_pre_eur','forecast','fee_eur','tm_eur_h','fee_origin']].merge(disp[['tm_id','t','number','short']],on=['tm_id','t'],how='left',validate='many_to_one')
    assert allpoints.number.notna().sum()==10
    premium=(allpoints.fee_eur-allpoints.tm_eur_t)/1e6
    allpoints['in_view']=premium.between(-12,16)
    assert allpoints.loc[allpoints.number.notna(),'in_view'].all()
    n['FeeShown']=str(allpoints.in_view.sum())
    out['fee-points.csv']=allpoints.to_csv(index=False)
    for name,file in [('local-shap','transfer_shap'),('learning','epochs_extended')]:
        df=pd.read_csv(root/'Interpretacja_transferow'/(file+'.csv'),float_precision='round_trip')
        if name=='local-shap':
            for player_name,tag in [('Victor Froholdt','Froholdt'),('Sebastian Szymański','Szymanski'),('Lucas Chevalier','Chevalier')]:
                example=df.loc[df.player.eq(player_name)].set_index('group',verify_integrity=True)
                (ident,date),=example[['tm_id','t']].drop_duplicates().itertuples(index=False,name=None)
                deal,=fees.loc[fees.tm_id.eq(ident)&fees.t.eq(date)].itertuples(index=False)
                for key,amount in [('Origin',deal.tm_eur_t),('Forecast',deal.forecast),('Fee',deal.fee_eur),('End',deal.tm_eur_h)]:
                    n[tag+key]=f'{amount/1e6:.2f}'
                if tag=='Chevalier':
                    n[tag+'Reference']=f'{example.reference_eur.iloc[0]/1e6:.2f}'
                    n[tag+'Net']=f'{example.contribution_eur.sum()/1e6:.2f}'
                if tag=='Froholdt':
                    n[tag+'Events']=f"{example.at['Match events','contribution_eur']/1e6:.2f}"
                    n[tag+'Context']=f"{example.at['Player and club context','contribution_eur']/1e6:.2f}"
            for (ident,t),z in df.groupby(['tm_id','t']):
                expected=fees.loc[fees.tm_id.eq(ident)&fees.t.eq(t),'forecast'].item()
                np.testing.assert_allclose(z.reference_eur.iloc[0]+z.contribution_eur.sum(),expected,atol=2.)
        else:
            from interpretation import CAP, DELTA, PATIENCE
            n.update(EpochCap=str(CAP),EpochPatience=str(PATIENCE),EpochDelta=str(DELTA),EpochChoices='8, 12 and 16')
            previous=pd.read_csv(root/'Interpretacja_transferow/epoch_trace.csv',float_precision='round_trip')
            first=df.loc[df.epoch<=df.original_epochs,previous.columns].reset_index(drop=True)
            pd.testing.assert_frame_equal(first,previous,atol=1e-8,rtol=0.)
            assert not df.duplicated(['role','split','epoch']).any()
            assert len(df.groupby('role'))==2 and df.groupby(['role','epoch']).split.nunique().eq(2).all()
            for role,tag in [('pole','Out'),('bramka','GK')]:
                trace=df[(df.role==role)&(df.split=='Validation')].sort_values('epoch')
                best=trace.loc[trace.log_mae.idxmin()]
                assert trace.epoch.to_list()==list(range(1,len(trace)+1))
                anchor=float('inf')
                for e,v in zip(trace.epoch,trace.log_mae):
                    if v<anchor-DELTA:anchor,last=v,e
                    if e>=16 and e-last>=PATIENCE:break
                assert e==len(trace) and (len(trace)==CAP or e-last>=PATIENCE)
                n[tag+'BestEpoch']=str(int(best.epoch))
                n[tag+'StopEpoch']=str(len(trace))
                n[tag+'EpochMin']=f'{best.log_mae:.5f}'
                n[tag+'EpochLast']=f'{trace.log_mae.iloc[-1]:.5f}'
        out[name+'.csv']=df.to_csv(index=False)
    return out


# Generate article tables and vector plots or check them against the frozen results.


HERE = Path(__file__).resolve().parent
LABELS = {'persistence':'Persistence','tm':'TM','tm_fifa':'TM + EA','tm_statsbomb':'TM + SB','tm_fifa_statsbomb':'TM + EA + SB'}
ROLE = {'pole':'Outfield', 'bramka':'Goalkeepers'}
MODEL = {'mlp':'MLP','mlp_gru_odslony':'MLP + views','mlp_gru':'MLP + matches','mlp_gru_mecze_odslony':'MLP + both GRUs','rf':'Random forest','gam':'GAM','catboost':'CatBoost'}
INK, TEAL, RED = '#212d38', '#15559B', '#B84B00'
mpl.rcParams.update({'font.size':9,'font.family':'DejaVu Sans','axes.spines.top':False,'axes.spines.right':False,'text.color':INK,'axes.labelcolor':INK,'pdf.fonttype':42,'axes.linewidth':.65})


def row(*cells):
    return ' & '.join(map(str,cells)) + r' \\'


def role_rows(rows):
    """Centre each role label over its rows and separate the groups."""
    groups = {}
    for line in rows:
        role, _, cells = line.partition(' & ')
        groups.setdefault(role, []).append(cells)
    result = []
    for role, group in groups.items():
        if result:
            result.append(r'\midrule')
        label = rf'\multirow[c]{{{len(group)}}}{{*}}{{{role}}}' if len(group) > 1 else role
        for i, cells in enumerate(group):
            result.append((label if i == 0 else '') + ' & ' + cells)
    return result


def table(alignment,header,rows):
    if header[0] == 'Role':
        rows = role_rows(rows)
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


def robustness(root, out, n):
    """Recompute distributions from predictions. Summarise the two sets of repeated fits."""
    import runpy
    from zipfile import ZipFile
    here = Path(__file__).resolve().parent
    script = runpy.run_path(str(here/'03_robustness.py'))
    frames = script['diagnostics'](root.resolve())
    for name in ['rolling-scores', 'seed-scores', 'seed-replay', 'test-bounds', 'test-contrasts']:
        path = here/'results/robustness'/(name+'.csv')
        if path.is_file():
            frames[name] = pd.read_csv(path, float_precision='round_trip')
        else:
            with ZipFile(here/'results/published.zip') as z:
                frames[name] = pd.read_csv(io.BytesIO(z.read(name+'.csv')), float_precision='round_trip')
    for key, df in frames.items():
        out[key+'.csv'] = df.to_csv(index=False)
    keys = ['role', 'source']
    prob = frames['probability-scores'].set_index(keys)
    scores = pd.read_csv(io.StringIO(out['primary-scores.csv'])).query("source != 'persistence'").set_index(keys).loc[prob.index]
    assert (prob.model == scores.model).all() and (prob.n == scores.n).all()
    np.testing.assert_allclose(prob.mae_eur, scores.mae_eur, atol=1e-5, rtol=0)
    seeds = frames['seed-scores']
    assert len(seeds) == 80 and not seeds.duplicated(keys+['seed']).any()
    assert set(seeds.seed) == set(script['SEEDS']) and len(seeds.groupby(keys)) == 8
    assert seeds.groupby(keys).size().eq(10).all()
    replay = frames['seed-replay'].set_index(keys).loc[prob.index]
    assert replay.seed.eq(42).all() and len(replay) == 8
    np.testing.assert_allclose(replay.archived_mae, prob.mae_eur, rtol=1e-10)
    n['ReplayDelta'] = f'{(replay.mae_eur - replay.archived_mae).abs().max():,.0f}'
    # Paired primary-test comparisons use identical weights and the same players.
    bounds = frames['test-bounds'].set_index(keys + ['setting'])
    paired = frames['test-contrasts'].set_index(['role', 'setting', 'origin'])
    assert bounds.index.is_unique and paired.index.is_unique
    assert len(bounds) == 16 and len(paired) == 12 and bounds.seed.eq(SEED).all()
    refit = bounds.xs('refit', level='setting').loc[prob.index]
    limited = bounds.xs('bounded', level='setting').loc[prob.index]
    for frame in (refit, limited):
        assert (frame.n == prob.n).all() and (frame.model == prob.model).all()
        np.testing.assert_allclose(frame.max_share, frame.max_abs_error/(frame.mae_eur*frame.n))
    n['BoundDelta'] = f'{(limited.mae_eur-refit.mae_eur).abs().max():,.0f}'
    n['TestMaxShare'] = f'{100*refit.max_share.max():.2f}'
    for (role, setting), group in paired.groupby(level=['role','setting']):
        pooled = paired.loc[role, setting, 'pooled']
        dated = group.drop(index='pooled', level='origin')
        assert len(dated) == 2 and dated.n.sum() == pooled.n
        for source, metric in [('tm_fifa','base_mae'), ('tm_fifa_statsbomb','full_mae')]:
            row_data = bounds.loc[role, source, setting]
            assert row_data.n == pooled.n and row_data.players == pooled.players
            np.testing.assert_allclose([pooled[metric], np.average(dated[metric],weights=dated.n)], row_data.mae_eur)
        np.testing.assert_allclose(group.gain_pct, 100*(1-group.full_mae/group.base_mae))
        prefix = ('Out' if role == 'pole' else 'GK') + ('Refit' if setting == 'refit' else 'Bound')
        for name, column in [('Gain','gain_pct'), ('Low','lower'), ('High','upper')]:
            n[prefix+name] = f'{pooled[column]:.2f}'
    n['SeedCount'] = seeds.seed.nunique()
    roll = frames['rolling-scores']
    assert not roll.duplicated(keys+['model','origin']).any() and len(roll) == 96
    assert (roll.validation_start < roll.origin).all() and set(roll.origin) == set(script['DATES'])
    assert roll.groupby(['role','origin']).n.nunique().eq(1).all()
    n.update(RollDates=roll.origin.nunique(), RollFirst='June '+min(roll.origin)[:4], RollLast='December '+max(roll.origin)[:4])
    n.update(ProbLow=50, ProbMid=80, ProbHigh=95)
    pooled = frames['entry-probability'].query("origin == 'pooled'").set_index('role')
    u = pooled.loc['pole']
    n.update(Crossing=u.carry_threshold*100, CrossValid=int(u.valid_crossings), CrossLow=u.lo*100, CrossHigh=u.hi*100,
             FreshProb=u.predicted_fresh*100, FreshTrue=u.observed_fresh*100)
    cal = frames['calibration']
    fields, history = [], []
    for role, prefix, label in [('pole', 'Out', 'Outfield'), ('bramka','GK','GK')]:
        data = seeds.loc[seeds.role.eq(role)].pivot(index='seed', columns='source', values='mae_eur')
        values = 100*(1-data.tm_fifa_statsbomb/data.tm_fifa)
        n[prefix+'SeedWins'] = int((values > 0).sum())
        for stat, v in [('Mean',values.mean()), ('Low',values.min()), ('High',values.max())]:
            n[prefix+'Seed'+stat] = f'{v:.2f}'
        part = roll.loc[roll.role.eq(role)]
        all_dates = part.pivot(index=['origin','n'],columns=['model','source'],values='mae_eur')
        n[prefix+'RollN'] = int(all_dates.index.get_level_values('n').to_numpy().sum())
        n[prefix+'RollWins'] = int((all_dates.mixture.tm_fifa_statsbomb < all_dates.mixture.tm_fifa).sum())
        means = part.groupby(['model','source']).apply(lambda g: pd.Series(
            {col:np.average(g[col],weights=g.n) for col in ['mae_eur','bounded_mae']}))
        n[prefix+'RollGain'] = f"{100*(1-means.loc[('mixture','tm_fifa_statsbomb'),'mae_eur']/means.loc[('mixture','tm_fifa'),'mae_eur']):.2f}"
        f = prob.loc[(role,'tm_fifa_statsbomb')]
        n[prefix+'Skill'] = f'{100*f.skill:.2f}'
        bins = cal.query("role==@role and source=='tm_fifa_statsbomb' and direction=='same'")
        assert bins.n.sum() == f.n
        for col,name in [('predicted','StayPred'),('observed','StayTrue')]:
            n[prefix+name] = 100*np.average(bins[col], weights=bins.n)
        n[prefix+'MassHalf'] = 100*f.mass50
        n[prefix+'CoverHalf'] = 100*f.coverage50
        n[prefix+'CoverHigh'] = 100*f.coverage95
        for source in SOURCES:
            p = prob.loc[(role,source)]
            a = data[source]/1000
            def best(v, flag):
                return r'\textbf{'+v+'}' if flag else v
            win = p.brier == prob.loc[role].brier.min()
            fields.append(row(label, LABELS[source], best(f'{p.brier:.3f}',win), best(f'{100*p.skill:.2f}',win),
                              *[f'{100*p["coverage"+str(h)]:.1f}' for h in (50,80,95)],
                              f'{a.mean():.1f} $\\pm$ {a.std():.1f}', f'{a.min():.1f}--{a.max():.1f}'))
            cells = []
            for col in ('mae_eur','bounded_mae'):
                pair = [means.loc[(m,source),col]/1000 for m in ('scalar','mixture')]
                for val in pair:
                    shown = f'{val:,.1f}' if val < 10000 else f'{val:,.0f}'
                    cells.append(best(shown, val==min(pair)))
            history.append(row(label, LABELS[source], *cells))
    out['probability.tex'] = table('llrrrrrrr', ['Role','Inputs',r'BS $\downarrow$',r'Skill $\uparrow$',r'PI50',r'PI80',r'PI95',r'MAE $\pm$ SD','Range'], fields)
    out['rolling.tex'] = table('llrrrr',['Role','Inputs',r'Scalar $\downarrow$',r'Mixture $\downarrow$',r'Scalar (B) $\downarrow$',r'Mixture (B) $\downarrow$'],history)
    extreme = roll.loc[roll.max_share.idxmax()]
    assert (extreme.role,extreme.source,extreme.origin,extreme.model)==('pole','tm_statsbomb','2022-12-31','mixture')
    n.update(ExtremeDate='December '+extreme.origin[:4], ExtremeShare=f'{100*extreme.max_share:.3f}',
             ExtremeRaw=f'{extreme.mae_eur/1e9:.2f}', ExtremeBound=f'{extreme.bounded_mae/1e3:.1f}')


def scouting(root, out, n, membership):
    """Derive shortlist metrics from the same validation winners as the main table."""
    script = Path(__file__).resolve().with_name('03_scouting.R')
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        (folder/'primary-scores.csv').write_text(out['primary-scores.csv'])
        # Individual league flags are temporary and stay out of public results.
        membership.to_csv(folder/'membership.csv', index=False)
        subprocess.run(['Rscript', '--vanilla', str(script), str(root), tmp, str(folder/'membership.csv')], check=True)
        for name in ['scouting-counts.csv', 'scouting-contrasts.csv', 'scouting-overlap.csv', 'scouting-union.csv',
                     'scouting-rankings.csv', 'scouting-rank-contrasts.csv',
                     'scouting-youth-summary.csv', 'youth-shortlist.csv']:
            out[name] = (folder/name).read_text()
    scouting_numbers(out, n)


def scouting_numbers(out, n):
    """Use unrounded counts for every figure quoted in the scouting section."""
    rows = pd.read_csv(io.StringIO(out['scouting-counts.csv']))
    ci = pd.read_csv(io.StringIO(out['scouting-contrasts.csv']))
    d = rows.query("origin == 'pooled' and budget == 20")
    overlap = pd.read_csv(io.StringIO(out['scouting-overlap.csv']))
    z = overlap.query("role == 'pole' and threshold == 50 and origin == 'pooled' and reference == 'tm_fifa' and rule == 'tm_fifa_statsbomb'").iloc[0]
    n.update(ScoutRetained=int(z.retained), ScoutNew=int(z.gained), ScoutLost=int(z.lost),
             ScoutMissed=int(z.missed), ScoutReplaced=int(z.replaced))
    n.update(ScoutBudget=20, ScoutMin=int(rows.budget.min()), ScoutMax=int(rows.budget.max()),
             ScoutModerate=25, ScoutLarge=50)
    for pct, label in [(0,'Any'), (25,'Mid'), (50,'High')]:
        z = d.query("role == 'pole' and band == 'all' and threshold == @pct").set_index('rule')
        all_sources = z.loc['tm_fifa_statsbomb']
        gain = ci.query("role == 'pole' and threshold == @pct and reference == 'tm_fifa' and rule == 'tm_fifa_statsbomb'").iloc[0]
        n['Scout'+label+'Extra'] = int(all_sources.hits - z.loc['tm_fifa'].hits)
        for key, col in [('Gain','gain_pp'), ('Low','low_pp'), ('High','high_pp')]:
            n['Scout'+label+key] = f'{gain[col]:.2f}'
        if pct == 50:
            n.update(ScoutHits=int(all_sources.hits), ScoutTotal=int(all_sources.positives),
                     ScoutSlots=int(all_sources.k), ScoutRecall=100*all_sources.recall,
                     ScoutAgeExtra=int(all_sources.hits-z.loc['age'].hits))
    bands = d.query("role == 'pole' and band == 'stratified' and threshold == 50").set_index('rule')
    n['ScoutBandHits'] = int(bands.loc['tm_fifa_statsbomb','hits'])
    n['ScoutBandExtra'] = int(bands.loc['tm_fifa_statsbomb','hits'] - bands.loc['tm_fifa','hits'])
    gk = d.query("role == 'bramka' and band == 'all' and threshold == 50").set_index('rule')
    n.update(ScoutGkTotal=int(gk.loc['tm_fifa','positives']), ScoutGkHits=int(gk.loc['tm_fifa','hits']),
             ScoutGkFull=int(gk.loc['tm_fifa_statsbomb','hits']))

    # The effect of changing the ranking rule differs from adding a data source.
    ranks = pd.read_csv(io.StringIO(out['scouting-rankings.csv']))
    ci_rank = pd.read_csv(io.StringIO(out['scouting-rank-contrasts.csv']))
    pool = ranks.query("origin == 'pooled' and threshold == 50")
    small = pool.query("role == 'pole' and sample == 'all' and source == 'tm_fifa_statsbomb' and score == 'tail'").set_index('budget')
    n.update(ScoutTightHits=int(small.at[5,'hits']), ScoutTightK=int(small.at[5,'k']),
             ScoutTightP=100*small.at[5,'precision'], ScoutTightLift=f"{small.at[5,'lift']:.2f}",
             ScoutMiddleBudget=10, ScoutMiddleP=100*small.at[10,'precision'],
             ScoutWideP=100*small.at[20,'precision'])
    panel = pool.query('budget == 20').set_index(['role','sample','source','score'])
    full = 'tm_fifa_statsbomb'
    for role, tag in [('pole','Out'), ('bramka','GK')]:
        for sample, suffix in [('all',''), ('every_club','Covered')]:
            key = 'Rank'+tag+suffix
            current = panel.loc[role, sample, full, 'tail']
            n[key+'Precision'] = 100*current.precision
            n[key+'Recall'] = 100*current.recall
            n[key+'Positive'] = int(current.positives)
            n[key+'Ties'] = float(panel.at[(role, sample, full, 'median'),'tie_mean_hits'])
            for label, src, score in [('Scalar',full,'scalar'), ('Up',full,'up'), ('Events','tm_fifa','tail')]:
                n[key+label+'Hits'] = int(current.hits - panel.at[(role, sample, src, score),'hits'])
    pairs = ci_rank.query('threshold == 50').set_index(['role','sample','reference','rule'])
    for tag, role, sample, ref, rule in [
            ('Up','pole','all',full+':up',full+':tail'),
            ('EA','pole','all','tm_statsbomb:tail',full+':tail'),
            ('FirstEA','pole','all','tm:tail','tm_fifa:tail'),
            ('FirstSB','pole','all','tm:tail','tm_statsbomb:tail'),
            ('Covered','pole','every_club','tm_fifa:tail',full+':tail'),
            ('CoveredGK','bramka','every_club','tm_fifa:tail',full+':tail')]:
        gain = pairs.loc[role, sample, ref, rule]
        for name, col in [('Gain','gain_pp'), ('Low','low_pp'), ('High','high_pp')]:
            n['Rank'+tag+name] = f'{gain[col]:.2f}'

    youth = pd.read_csv(io.StringIO(out['scouting-youth-summary.csv'])).iloc[0]
    n.update(YouthN=int(youth.n), YouthHits=int(youth.hits), YouthListed=int(youth.listed),
             YouthSuccess=int(youth.listed_hits), YouthMin=int(youth.min_age),
             YouthMax=int(youth.max_age), YouthCap=int(youth.cap_m))
    # Compute lift from the unrounded hit rates for this single forecast date.
    top = pd.read_csv(io.StringIO(out['youth-shortlist.csv'])).head(int(youth.listed))
    danish = top.loc[top.league.eq('Danish Superliga')]
    assert len(danish) > 0 and danish.hit.all()
    precision = youth.listed_hits / youth.listed
    rate = youth.hits / youth.n
    n.update(YouthPrecision=f'{100*precision:.0f}', YouthBase=f'{100*rate:.1f}',
             YouthLift=f'{precision/rate:.2f}', YouthDanish=len(danish))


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
    from evaluation import comparison
    value_rows = []
    catalog, primary, ci, entries, dated_entries = comparison(root, c, value_rows)
    from league_coverage import coverage_exhibits
    coverage, membership = coverage_exhibits(root, pd.concat(value_rows), catalog, c, n)
    out.update(coverage)
    # Keep individual losses in memory and publish aggregate results.
    script = Path(__file__).resolve().with_name('04_tables_figures.R')
    result = subprocess.run(['Rscript', '--vanilla', str(script), '--value-sensitivity', str(DRAWS), str(SEED)],
                            input=pd.concat(value_rows).to_csv(index=False), text=True, capture_output=True, check=True)
    value_groups = pd.read_csv(io.StringIO(result.stdout)).set_index(['role','band'])
    out['value-sensitivity.csv'] = result.stdout
    value_table = []
    for role in ROLES:
        group = value_groups.loc[role]
        total, low, high = (group.loc[b] for b in ('all','below','above'))
        assert low.n + high.n == total.n
        for source, metric in [('tm_fifa','base_mae'), ('tm_fifa_statsbomb','full_mae')]:
            saved = primary.loc[primary.role.eq(role) & primary.source.eq(source)].iloc[0]
            np.testing.assert_allclose([total.n, total[metric]], [saved.n, saved.mae_eur])
            np.testing.assert_allclose(low.n*low[metric] + high.n*high[metric], total.n*total[metric])
        for band, value in [('All',total),(r'$\leq '+f'{low.cutoff/1e6:g}$',low),(r'$> '+f'{high.cutoff/1e6:g}$',high)]:
            errors = [value.base_mae, value.full_mae]
            amounts = [r'\textbf{'+f'{e/1e6:.3f}'+'}' if e==min(errors) else f'{e/1e6:.3f}' for e in errors]
            interval = f'{value.gain_pct:.2f} [{value.lower:.2f}, {value.upper:.2f}]'
            value_table.append(row('Outfield' if role=='pole' else 'GK', band, f'{value.n:,.0f}', f'{value.players:,.0f}', *amounts, interval))
    out['value-sensitivity.tex'] = table('llrrrrr',['Role','Start (EUR m)','$n$','Players',r'TM + EA $\downarrow$',r'+ SB $\downarrow$',r'Gain (\%) $\uparrow$ [CI]'],value_table)
    high = value_groups.loc['bramka','above']
    n.update(GKHighRows=int(high.n), GKHighPlayers=int(high.players),
             OutValueLOOLow=f"{value_groups.loc[('pole','all'),'loo_min']:.2f}",
             OutValueLOOHigh=f"{value_groups.loc[('pole','all'),'loo_max']:.2f}")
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
        for z in part.itertuples():
            model=names[z.model]+(' (L)' if z.mask=='lasso' else ' (F)') if z.source!='persistence' else '---'
            values=(z.mae_eur,z.rmse_eur,z.mape_proc)
            cells=(f'{values[0]/1e6:.3f}',f'{values[1]/1e6:.3f}',f'{values[2]:.2f}')
            lines.append(row('Outfield' if role=='pole' else 'GK',LABELS[z.source],model,*[r'\textbf{'+a+'}' if x==mn else a for a,x,mn in zip(cells,values,minima)]))
    out['scores.tex']=table('lllrrr',['Role','Inputs','Selected model',r'MAE $\downarrow$',r'RMSE $\downarrow$',r'MAPE $\downarrow$'],lines)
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
    # Additional comparisons are reported in the public results archive.
    caps = []
    for role in ROLES:
        test=c[CASE,role]['testowy']
        g=pairs.query("badanie==@CASE and wybor=='globalny' and proba=='wszystkie' and grupa==@role").set_index('wariant')
        # Check each published paired interval against the two individual forecast files.
        selboth=pd.read_csv(files/'porownanie_440/wybor_walidacyjny.csv').query("badanie==@CASE and wybor=='globalny' and proba=='wszystkie' and grupa==@role")
        from evaluation import forecast, losses
        ds=[]
        for v in SOURCES:
            gr=selboth[selboth.wariant.eq(v)].set_index('scenariusz',drop=False)
            loss=[losses(test,forecast(root/name,gr.loc[arm],test)[0])[:,0] for name,arm in [(OLD,'dotychczasowe'),(NEW,'uzupelnione')]]
            ds.append(loss[1]-loss[0])
        vals=intervals(test.index.get_level_values('tm_id'),np.column_stack(ds))
        np.testing.assert_allclose(vals,g.loc[list(SOURCES),['delta_mae_eur','dol_95_mae_eur','gora_95_mae_eur']],rtol=1e-8,atol=.00001)
        for source, (estimate, lo, hi) in zip(SOURCES, vals):
            caps.append(dict(role=role, source=source, delta_mae_eur=estimate, lower_eur=lo, upper_eur=hi))
    out['international-coverage.csv'] = pd.DataFrame(caps).to_csv(index=False)

    # Compare histories within each role and forecast horizon using all three sources.
    scenarios = [('polrocze_tm', 6, 'original', False), (CASE, 6, 'augmented', False),
                 ('polrocze_urazy_historia', 6, 'augmented', True),
                 ('rok_tm', 12, 'original', False), ('rok_urazy', 12, 'augmented', False)]
    histories = [dict(role=role, months=months, injuries=injuries, revision_count=count,
                      mae_eur=s[case,role,SOURCES[-1],'wszystkie'][0])
                 for role in ROLES for case, months, injuries, count in scenarios]
    out['injury-history.csv'] = pd.DataFrame(histories).to_csv(index=False)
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

    est,lo,hi=ci['pole']['Events | EA']/1000
    n.update(OutEventsGivenEAGain=-est,OutEventsGivenEALow=-hi,OutEventsGivenEAHigh=-lo)
    out.update(extended(root,fees,examples,n,row,table,vector,LABELS,MODEL,family))
    from network_comparisons import threshold_exhibits
    out.update(threshold_exhibits(root,c,row,LABELS))
    thresholds=pd.read_csv(io.StringIO(out['threshold-contrasts.csv']))
    for z in thresholds.query("source=='tm_fifa_statsbomb' and reference=='mixture'").itertuples():
        prefix=('Out' if z.role=='pole' else 'GK')+'MixOverThreshold'
        for suffix,amount in [('',z.threshold_minus_reference_mae),('Low',z.lower_eur),('High',z.upper_eur)]:
            n[prefix+suffix]=f'{amount/1000:.1f}'
    from interpretation import importance_exhibits as winner_importance_exhibits
    out.update(winner_importance_exhibits(root,primary))
    shuffles=pd.read_csv(io.StringIO(out['importance-permutations.csv']))
    for role,key in [('pole','OutEventFirst'),('bramka','GKEventFirst')]:
        values=shuffles.loc[shuffles.role.eq(role)].pivot(index='repeat',columns='group',values='delta_log_mae')
        n[key]=int(values['Match events'].gt(values.drop(columns='Match events').max(axis=1)).sum())
    from network_comparisons import tabular_exhibits as direction_exhibits
    dated_heads, direction_tables = direction_exhibits(root,c,select,n,row,table,LABELS)
    out.update(direction_tables)
    fixed = pd.read_csv(io.StringIO(out['direction-metrics.csv'])).query("sample=='all' and model=='mixture'")
    fixed = fixed.set_index(['role','source']).mae_eur
    contrast = pd.read_csv(io.StringIO(out['direction-sources.csv'])).query("role=='pole' and contrast=='Add SB to TM + EA'").iloc[0]
    earlier = dated_entries.query("role=='pole' and status=='all'").sort_values('origin').iloc[0]
    n.update(TabBase=fixed['pole','tm_fifa']/1000,TabFull=fixed['pole','tm_fifa_statsbomb']/1000,
             TabGain=-contrast.estimate/1000,TabLo=-contrast.upper/1000,TabHi=-contrast.lower/1000,
             GKSelectedK=primary.query("role=='bramka' and source=='tm_fifa_statsbomb'").mae_eur.item()/1000,
             GKTabularK=fixed['bramka','tm_fifa_statsbomb']/1000,FirstGainK=earlier.gain_eur/1000,
             FirstLowK=earlier.lower_eur/1000,FirstHighK=earlier.upper_eur/1000,
             OutCoveredCarryShare=100*n['OutCoveredCarry']/n['OutCoveredN'])
    from evaluation import dated_exhibits
    out.update(dated_exhibits(root,dated_entries,dated_heads,fees,n,row,table))
    from network_comparisons import recurrent_exhibits
    out.update(recurrent_exhibits(root,n,row,table,LABELS))
    scouting(root, out, n, membership)
    out['search.tex']=search_table(code)
    robustness(root, out, n)
    out['numbers.tex']=''.join(r'\newcommand{\val'+key+'}{'+(value if isinstance(value,str) else f'{value:.2f}' if key in ('FeeGain','FeeModel','FeeLow','FeeHigh','FeeBase') else f'{value:.1f}' if isinstance(value,(float,np.floating)) else f'{value:,}')+'}\n' for key,value in n.items())
    # Typeset numeric signs without touching dates, text hyphens, missing entries or TeX commands.
    for key in list(out):
        if key.endswith('.tex'):
            out[key]=re.sub(r'(?<![\w$-])-(?=\d)',r'$-$',out[key])

    out.update(statistical_figures(out))
    return out,checks


def equal_pdf_view(left,right):
    # TeX font-resource identifiers can vary between otherwise identical PDFs.
    with TemporaryDirectory() as tmp:
        other=Path(tmp)/'regenerated.pdf'
        other.write_bytes(right)
        def signature(pdf):
            layout=subprocess.check_output(['pdftotext','-bbox-layout',str(pdf),'-'])
            body=layout[layout.index(b'<body>'):]
            prefix=Path(tmp)/pdf.stem
            subprocess.run(['pdftoppm','-png','-r','170',str(pdf),str(prefix)],check=True)
            pages=sorted(prefix.parent.glob(prefix.name+'-*.png'))
            return body,[hashlib.sha256(page.read_bytes()).digest() for page in pages]
        return signature(left)==signature(other)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--check',action='store_true',help='Verify all archived scores, exact table contents and rendered figures.')
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--refresh', choices=['explanations', 'threshold'],
                        help='Recompute a supporting analysis from the saved private study before rendering.')
    args=parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.refresh == 'explanations':
        from interpretation import explain_scalar_models, explain_transfers, explain_winner, check_epochs
        explain_scalar_models(args.root, args.root/'Interpretacja_polrocze_kadra365')
        explain_transfers(args.root, args.root/'Interpretacja_transferow')
        for role in ROLES:
            explain_winner(args.root, args.root/'Interpretacja_trzy_zrodla_tabela3', role)
        check_epochs(args.root, args.root/'Interpretacja_transferow')
    elif args.refresh == 'threshold':
        from network_comparisons import validation_predictions
        validation_predictions(args.root, args.root/'MLP_prog_zerowania')
    outputs,checks=build(args.root,args.check)
    for name,value in outputs.items():
        data=value if isinstance(value,bytes) else value.encode()
        path=args.out/name
        if args.check:
            if path.read_bytes() != data and not (path.suffix == '.pdf' and equal_pdf_view(path, data)):
                raise ValueError(f'Exhibit differs from its source: {name}')
        else:path.write_bytes(data)
    print(f'{len(outputs)} reproducible exhibits and data files. {checks} forecast-summary metrics independently checked.')
