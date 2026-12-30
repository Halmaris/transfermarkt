"""Compare the tabular, recurrent and thresholded forecasts on common player dates."""

import numpy as np
import pandas as pd
import torch
from scipy.special import ndtr

from study_files import input_file

from evaluation import (
    CASE, KEY, METRICS, NEW, ROLES, SOURCES, by_origin, forecast, intervals, losses, read_json,
    scores,
)
from mixtures import N_TRIALS, RECURRENT_STUDY, TABULAR_STUDY, jobs, reference

# Audit the direction mixture against the original forecasts on the same player dates.


def check_medians(df):
    """Check that the mixture CDF straddles one half at every stored median."""
    p=df[['p_down','p_zero','p_up']].to_numpy()
    np.testing.assert_allclose(p.sum(axis=1),1.,atol=2e-12)
    assert (p>=0).all() and (p<=1).all()
    assert df[['sigma_down','sigma_up']].gt(0).all().all()
    z=df.y_hat.to_numpy()
    assert np.isfinite(df[['mu_down','mu_up','sigma_down','sigma_up','y_hat']]).all().all()
    for col,direction,flag in [('down',0,z<0),('up',2,z>0)]:
        prob=ndtr((np.log(np.abs(z[flag]))-df.loc[flag,'mu_'+col])/df.loc[flag,'sigma_'+col])
        np.testing.assert_allclose(p[flag,direction]*(1-prob),.5,atol=1e-10)
    assert (p[z==0,0]<=.5).all() and (p[z==0,2]<=.5).all()


def tabular_comparison(root,cohorts,selected):
    dated = []
    exp=root/NEW
    metric_rows=[];contrasts=[];diagnostics=[];settings=[];source_effects=[]
    for role in ROLES:
        abs_loss={}
        ds=cohorts[CASE,role]
        t=ds['testowy']
        stay=t.tm_eur_t.eq(t.tm_eur_h).to_numpy()
        ids=t.index.get_level_values('tm_id')
        ydir=np.sign(t.y.to_numpy()).astype(int)+1
        priors=np.bincount(np.sign(pd.concat([ds['uczacy'],ds['walidacyjny']]).y.to_numpy()).astype(int)+1,minlength=3)
        priors=priors/priors.sum()
        onehot=np.eye(3)[ydir]
        for source in SOURCES:
            f=root/TABULAR_STUDY/role/source
            meta=read_json(f/'done.json')
            trials=pd.read_csv(f/'trials.csv')
            assert len(trials)==N_TRIALS==meta['trials'] and trials.state.eq('COMPLETE').all() and trials.number.nunique()==N_TRIALS
            assert np.isfinite(trials.value).all() and np.isclose(trials.value.min(),meta['val_log_mae'])
            opt=trials.set_index('number').loc[meta['trial']]
            for k,v in meta['params'].items():np.testing.assert_allclose(opt['params_'+k],v)
            assert np.isclose(opt['value'],meta['val_log_mae']) and meta['n_test']==len(t)
            assert (meta['role'],meta['source'])==(role,source)
            prof=read_json(f/'refit.json')
            assert prof['parameters']==meta['parameters'] and prof['max_abs_difference']<1e-10

            settings.append({'role':role,'source':source,'mask':meta['regime'],'trial':meta['trial'],'validation_log_mae':meta['val_log_mae'],'parameters':meta['parameters'],**meta['params']})
            data=pd.read_csv(f/'forecasts.csv.gz',float_precision='round_trip').set_index(KEY,verify_integrity=True).sort_index()
            pd.testing.assert_index_equal(data.index,t.index)
            pd.testing.assert_frame_equal(data[['h','tm_eur_t','tm_eur_h']],t[['h','tm_eur_t','tm_eur_h']],check_dtype=False)
            np.testing.assert_allclose(data.y,np.log(t.tm_eur_h/t.tm_eur_t),atol=1e-12)
            check_medians(data)
            ref=reference(exp,role,source)
            assert meta['regime']==ref.wejscie
            old=selected.query('badanie==@CASE and grupa==@role and wariant==@source')
            assert len(old)==1
            settings[-1].update(scalar_validation_mae=ref.mae_log_walidacja,
                                original_validation_mae=old.iloc[0].mae_log_walidacja,
                                original_model=old.iloc[0].metoda,fit_s=prof['fit_s'],predict_s=prof['predict_s'],refit_difference=prof['max_abs_difference'],
                                would_select_mixture=meta['val_log_mae']<old.iloc[0].mae_log_walidacja)
            base={'mixture':data.y_hat.to_numpy(),'scalar_mlp':forecast(exp,ref,t)[0],
                  'original_selected':forecast(exp,old.iloc[0],t)[0],'persistence':np.zeros(len(t))}
            raw={model:losses(t,pred) for model,pred in base.items()}
            abs_loss[source]=raw['mixture'][:,0]
            if source==SOURCES[-1]:
                dated.extend(by_origin(t,role,raw['scalar_mlp'][:,0],raw['mixture'][:,0]))
            for model,matrix in raw.items():
                for sample,mask in [('all',np.ones(len(t),dtype=bool)),('changed',~stay),('unchanged',stay)]:
                    metric_rows.append(dict(role=role,source=source,model=model,sample=sample,n=int(mask.sum()),**dict(zip(METRICS,scores(matrix[mask])))))
            comp=['scalar_mlp','original_selected','persistence']
            delta=intervals(ids,np.column_stack([raw['mixture'][:,0]-raw[model][:,0] for model in comp]))
            for model,(est,lo,hi) in zip(comp,delta):
                contrasts.append(dict(role=role,source=source,reference=model,delta_MAE_EUR=est,lower=lo,upper=hi))
            probs=data[['p_down','p_zero','p_up']].to_numpy()
            zero=data.y_hat.eq(0).to_numpy()
            diag=dict(role=role,source=source,n=len(t),actual_zero=int(stay.sum()),predicted_zero=int(zero.sum()),
                      correct_zero=int((zero&stay).sum()),zero_recall=(zero&stay).sum()/stay.sum(),
                      zero_precision=(zero&stay).sum()/zero.sum() if zero.any() else np.nan,
                      multiclass_accuracy=(probs.argmax(axis=1)==ydir).mean(),
                      multiclass_brier=np.square(probs-onehot).sum(1).mean(),
                      prior_brier=np.square(priors-onehot).sum(1).mean())
            diagnostics.append(diag)
        source_pairs=[('Add EA to TM',SOURCES[1],SOURCES[0]),('Add SB to TM',SOURCES[2],SOURCES[0]),
                      ('Add EA to TM + SB',SOURCES[3],SOURCES[2]),('Add SB to TM + EA',SOURCES[3],SOURCES[1])]
        est=intervals(ids,np.column_stack([abs_loss[a]-abs_loss[b] for _,a,b in source_pairs]))
        for (contrast,_,_),(value,low,high) in zip(source_pairs,est):
            source_effects.append(dict(role=role,contrast=contrast,estimate=value,lower=low,upper=high))
    return tuple(map(pd.DataFrame, (dated, metric_rows, contrasts, diagnostics, settings, source_effects)))


# Reconcile each recurrent direction forecast with its tabular comparator on identical rows.


NAMES={'tabular':'Tabular only','matches':'Matches','views':'Readership','both':'Both sequences'}
ORDER=list(NAMES)


def load_fit(f, target, expected_trials=N_TRIALS):
    meta=read_json(f/'done.json')
    trials=pd.read_csv(f/'trials.csv').query("state=='COMPLETE'")
    assert len(trials)==expected_trials==meta['trials'] and trials.number.nunique()==expected_trials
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
        target=pd.read_csv(input_file(root/NEW/'dane'/CASE/'zbiory'/role/'testowy/wynik.csv.gz'),float_precision='round_trip').set_index(KEY).sort_index()
        unchanged=target.tm_eur_t.eq(target.tm_eur_h).to_numpy()
        for source in SOURCES:
            paths={b:root/RECURRENT_STUDY/role/source/b for b in ORDER[1:] if (role,source,b) in studied}
            if partial and not all((p/'done.json').is_file() for p in paths.values()):continue
            base,x=load_fit(root/TABULAR_STUDY/role/source,target)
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


# A validation-calibrated zero threshold for the scalar tabular MLP.


OUTPUT = 'MLP_prog_zerowania'
VALIDATION = 'prognozy_walidacyjne.csv.gz'


def validation_predictions(root, out):
    """Recreate the validation predictions from training only, using the archived trial and mask."""
    exp = root/NEW
    from networks import dopasuj
    from model_inputs import wczytaj_zbior
    torch.set_num_threads(1)
    frames = []
    for role in ROLES:
        for source in SOURCES:
            ref = reference(exp, role, source)
            folder = exp/CASE/'porownanie'/role/source/'mlp'/ref.wejscie
            params = read_json(folder/'parametry.json')
            run = read_json(folder/'gotowe.json')
            mask = exp/CASE/'selekcja_lasso' if ref.wejscie == 'lasso' else None
            inputs = dict(folder_selekcji=mask, etap='strojenie' if mask else None)
            data = exp/'dane'/CASE/'zbiory'
            train, y, _ = wczytaj_zbior(data, role, source, 'uczacy', **inputs)
            val, yv, _ = wczytaj_zbior(data, role, source, 'walidacyjny', **inputs)
            assert y.h.max() <= yv.index.get_level_values('t').min() and y.index.intersection(yv.index).empty
            assert int(ref.indeks_proby) == params['indeks_proby'] and run['n_trials'] == 100
            pred = dopasuj('mlp', params['wybrane'], train, y.y, val, seed=run['seed']).astype('float64')
            mae = np.abs(pred-yv.y.to_numpy()).mean()
            np.testing.assert_allclose(mae, [ref.mae_log_walidacja, params['mae_log_walidacja']], atol=1e-8, rtol=0)
            frames.append(yv[['y']].assign(role=role, source=source, mask=ref.wejscie, scalar=pred))
            print(role, source, ref.wejscie, 'validation log MAE', mae, flush=True)
    out.mkdir(exist_ok=True, parents=True)
    staging = out/'validation.tmp.gz'
    pd.concat(frames).to_csv(staging)
    staging.replace(out/VALIDATION)


def choose_threshold(y, pred):
    """Minimise validation absolute log error over all distinct threshold decisions."""
    y, pred = np.asarray(y), np.asarray(pred)
    assert len(y) and y.shape == pred.shape and np.isfinite([y,pred]).all()
    order = np.argsort(abs(pred), kind='stable')
    magnitude = abs(pred[order])
    # Crossing a tied magnitude switches every observation at that magnitude together.
    delta = np.abs(y[order])-np.abs(y[order]-pred[order])
    ends = np.r_[magnitude[1:] != magnitude[:-1], True] & (magnitude > 0)
    thresholds = np.r_[0., magnitude[ends]]
    extra_loss = np.r_[0., np.cumsum(delta, dtype=np.longdouble)[ends]]
    return float(thresholds[np.argmin(extra_loss)])


def threshold_comparison(root, cohorts):
    val = pd.read_csv(root/OUTPUT/VALIDATION, float_precision='round_trip')
    assert set(val.groupby(['role','source']).groups) == {(r,s) for r in ROLES for s in SOURCES}
    records, comparisons = [], []
    for role in ROLES:
        test = cohorts[CASE,role]['testowy']
        target = cohorts[CASE,role]['walidacyjny']
        assert target.h.max() <= test.index.get_level_values('t').min()
        for source in SOURCES:
            v = val.loc[val.role.eq(role) & val.source.eq(source)].set_index(KEY,verify_integrity=True).sort_index()
            pd.testing.assert_index_equal(v.index, target.index)
            np.testing.assert_allclose(v.y, target.y, atol=1e-12)
            ref = reference(root/NEW,role,source)
            assert v['mask'].eq(ref.wejscie).all()
            p, y = v.scalar.to_numpy(), target.y.to_numpy()
            scalar_val = np.abs(y-p).mean()
            np.testing.assert_allclose(scalar_val, ref.mae_log_walidacja, atol=1e-8, rtol=0)
            tau = choose_threshold(y,p)
            gated_val = np.abs(y-np.where(abs(p)<=tau,0.,p)).mean()
            assert gated_val <= scalar_val+1e-12
            ordinary, _ = forecast(root/NEW,ref,test)
            meta, mixture = load_fit(root/TABULAR_STUDY/role/source,test)
            assert ref.wejscie == meta['regime']
            models = [ordinary, np.where(abs(ordinary)<=tau,0.,ordinary), mixture.y_hat.to_numpy()]
            errors = [losses(test,z) for z in models]
            metrics = np.array([scores(e) for e in errors])
            for method, vloss, z, scoreset in zip(('scalar','threshold','mixture'),
                    (scalar_val,gated_val,meta['val_log_mae']),models,metrics):
                records.append(dict(role=role,source=source,model=method,mask=ref.wejscie,
                                    threshold=tau if method=='threshold' else np.nan,
                                    validation_log_mae=vloss,n_validation=len(v),n_test=len(test),
                                    n_zero=int((z==0).sum()),**dict(zip(METRICS,scoreset))))
            d = np.column_stack([errors[1][:,0]-errors[0][:,0],errors[1][:,0]-errors[2][:,0]])
            for other,(est,lo,hi) in zip(('scalar','mixture'),intervals(test.index.get_level_values('tm_id'),d)):
                comparisons.append(dict(role=role,source=source,reference=other,threshold_minus_reference_mae=est,
                                        lower_eur=lo,upper_eur=hi))
    return pd.DataFrame(records), pd.DataFrame(comparisons)
