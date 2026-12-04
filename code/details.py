"""Generate the literature, fitted-model, interpretation and transfer exhibits."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pandas as pd

from analyse import CASE, NEW, ROLES, SOURCES, read_json
from explain import GROUPS, IMPORTANCE_REPEATS, family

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
    # Pool squared within-band RMSEs; the published strata sum to 3,378 although the caption says 3,317.
    # Report the directly published upper-band result rather than guessing a corrected denominator.
    data=[
        ('muller2017','TM, WhoScored, web attention','Fee; rolling fits','3.36','6.00','---','---'),
        ('aydemir2022','TM, Wyscout, Google Trends','Fee; highest fee band','---','8.65','---','---'),
        ('wang2026','TM, Opta, StatsBomb','TM level; later season','---','2.94','0.949',r'8.73\%'),
        ('alasadi2022','FIFA game data','Game value; random forest','---','---','0.950','---'),
        ('fotache2026','TM, FBref','Square-root TM level','---','---','0.733','---'),
        ('yang2024','TM, price index','Log real fee; pre-pandemic test','---','---','0.670','---'),
        ('regalado2026','TM history','Log change; next revision','---','---','0.205','---')]
    rows=[row(r'\citet{'+k+'}',src,target,*scores) for k,src,target,*scores in data]
    return '\n'.join([r'\begin{tabularx}{\linewidth}{@{}lXXrrrr@{}}',r'\toprule',
        row('Study','Sources','Target / test','MAE','RMSE',r'$R^2$','MAPE'),r'\midrule',*rows,r'\bottomrule',r'\end{tabularx}',
        r'\par\smallskip\raggedright\scriptsize Aydemir et al. report the stacked model for 317 transfers above EUR 8.5 million (Table 3). On their native scales, Fotache et al. report RMSE 0.9636 in square-root EUR millions, Yang et al. report RMSE 0.86 in log real fees without contract duration (Appendix Table 3), and Regalado reports MAE 0.1970 in log changes (software benchmark). A dash denotes an unavailable or incommensurate entry.'])+'\n'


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
        comparison.append(row(r'\multicolumn{6}{@{}l}{\itshape '+('Outfield' if role=='pole' else 'Goalkeepers')+'}'))
        for method in ('gam','catboost','rf','mlp','mlp_gru','mlp_gru_mecze_odslony'):
            z=group.loc[method]
            size=z.parameters if method.startswith('mlp') else z['size']
            err=score.loc[method,'mae_eur']
            amount=f'{err/1e6:.3f}'
            comparison.append(row(models[method],'L' if z.regime=='lasso' else 'F',f'{size:,.0f}',f'{z.fit_s:.3f}',f'{1000*z.predict_s:.3f}',r'\textbf{'+amount+'}' if err==score.mae_eur.min() else amount))
    out['model-profiles.tex']=table('lcrrrr',['Model','Inputs','Size','Fit (s)','Predict (ms)',r'MAE $\downarrow$'],comparison)
    from transfers_revision import named
    ex=named(root,fees)
    n['PreDiff']=int(fees.tm_pre_eur.ne(fees.tm_eur_t).sum())
    n['FeePeople']=str(fees.tm_id.nunique())
    n['FeeArchive']=str(fees.fee_origin.eq('TM archive').sum())
    n['FeeSourced']=str(fees.fee_origin.ne('TM archive').sum())
    n['FeeAdded']=str(len(pd.read_csv(Path(__file__).resolve().parents[1]/'data/additional_fees.csv')))
    n['FeeTies']=str(((fees.tm_eur_t-fees.fee_eur).abs()-(fees.forecast-fees.fee_eur).abs()).round(2).eq(0).sum())
    n['FeeWorse']=str(len(fees)-n['FeeWins']-int(n['FeeTies']))
    assert ex.tm_pre_eur.eq(ex.tm_eur_t).all()
    country={'Türkiye':'TUR','Ecuador':'ECU','Spain':'ESP','France':'FRA','Denmark':'DEN','Netherlands':'NED',"Cote d'Ivoire":'CIV','Poland':'POL','Austria':'AUT','Guinea-Bissau':'GNB'}
    clubs={'RSC Anderlecht':'Anderlecht','LOSC Lille':'Lille','FC Copenhagen':'Copenhagen','Stade Rennais':'Rennes','Fenerbahce':'Fenerbahçe'}
    rows=[]
    for i,d in enumerate(ex.itertuples(),1):
        prices=[f'{v/1e6:.2f}' for v in (d.tm_eur_t,d.forecast,d.fee_eur,d.tm_eur_h)]
        errors=[abs(v-d.fee_eur) for v in (d.tm_eur_t,d.forecast)]
        if np.round(errors[0]-errors[1],2)!=0:
            j=int(np.argmin(errors));prices[j]=r'\textbf{'+prices[j]+'}'
        rows.append(row(i,d.short+' ('+country[d.tm_kraj_urodzenia]+')',d.age,clubs.get(d.from_team_name,d.from_team_name),clubs.get(d.to_team_name,d.to_team_name),*prices))
    out['fees.tex']=table('rlrllrrrr',['ID','Player (birth)','Age','From','To','Start','Model','Fee','End'],rows)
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
                if tag=='Froholdt':
                    n[tag+'Events']=f"{example.at['Match events','contribution_eur']/1e6:.2f}"
                    n[tag+'Context']=f"{example.at['Player and club context','contribution_eur']/1e6:.2f}"
            for (ident,t),z in df.groupby(['tm_id','t']):
                expected=fees.loc[fees.tm_id.eq(ident)&fees.t.eq(t),'forecast'].item()
                np.testing.assert_allclose(z.reference_eur.iloc[0]+z.contribution_eur.sum(),expected,atol=2.)
        else:
            from epoch_sensitivity import CAP, DELTA, PATIENCE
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
