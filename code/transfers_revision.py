"""Reconcile disclosed fees and apply the lowest validation loss within each role."""
from pathlib import Path
import unicodedata
import numpy as np
import pandas as pd
from analyse import CASE, NEW, KEY, ROLES, read_json

HERE=Path(__file__).resolve().parent

def winners(root):
    original=pd.read_csv(root/NEW/'porownanie_440/metryki.csv')
    original=original.query("badanie==@CASE and proba=='wszystkie' and scenariusz=='uzupelnione'")
    rows=[]
    for role in ROLES:
        for folder in ('Eksperyment_kierunek_100','Eksperyment_kierunek_GRU_100'):
            for f in (root/folder/role).rglob('done.json'):
                if not (f.parent/'forecasts.csv.gz').exists():continue
                meta=read_json(f)
                rows.append(dict(role=role,source=f.relative_to(root/folder/role).parts[0],branch=meta.get('branch','tabular'),mask=meta['regime'],val=meta['val_log_mae'],directory=f.parent))
    best=pd.DataFrame(rows).sort_values('val').drop_duplicates('role').set_index('role')
    assert all(best.loc[r,'val']<original[original.grupa==r].mae_log_walidacja.min() for r in ROLES)
    return best

def fee_cohort(root):
    folder=root/'Eksperyment_100/transfery/rozszerzone_100'
    old=pd.read_csv(folder/'proba_z_datami_ogloszen.csv.gz')
    screen=pd.read_csv(folder/'screening.csv.gz')
    new=screen.merge(pd.read_csv(HERE.parent/'data/additional_fees.csv'),on='name_salimt',validate='many_to_one',suffixes=('','_verified'))
    assert len(new)==6 and new.permanent_paid.all() and not new.loan_at_origin.any()
    assert new.timing.eq('date unverified').all() and (new.announcement>new.t).all() and (new.announcement<=new.h).all()
    assert new.known_agreement_date.isna().all()
    for col in ('fee_source','deal_source'):new[col]=new[col+'_verified']
    new['fee_eur']=new.fixed_eur
    new['player']=new.name_salimt
    new['timing']='announced after origin'
    new['known_agreement_date']=new.announcement
    old_ids=set(pd.read_csv(folder/'przyklady.csv').tm_id)
    old['illustrate']=old.tm_id.isin(old_ids)
    old['fee_origin']=np.where(old.fixed_fee_eur.notna(),'case evidence','TM archive')
    new['fee_origin']='case evidence'
    d=pd.concat([old,new],ignore_index=True)
    assert len(d)==285 and not d.duplicated(['tm_id','transfer_date','from_team_id','to_team_id']).any() and d.illustrate.sum()==10
    assert (d.fee_eur>0).all() and d.tm_pre_eur.notna().all()
    best=winners(root)
    quotes=[]
    for role,z in best.iterrows():
        q=pd.read_csv(z.directory/'forecasts.csv.gz',float_precision='round_trip');q['role']=role
        q['forecast']=q.tm_eur_t*np.exp(q.y_hat)
        quotes.append(q)
    d=d.merge(pd.concat(quotes)[['role',*KEY,'forecast','tm_eur_t','tm_eur_h']],on=['role',*KEY],how='left',validate='many_to_one',suffixes=('','_verified'))
    for col in ('tm_eur_t','tm_eur_h'):
        np.testing.assert_array_equal(d[col],d[col+'_verified'])
    assert d.forecast.notna().all()
    return d

def named(root,d):
    short=d.loc[d.illustrate==1].copy()
    ids=pd.read_csv(root/'Transfermarkt/indeks/identyfikatory_pilkarzy.csv.gz',usecols=['player_id','date_of_birth_salimt','date_of_birth_dcaribou']).rename(columns={'player_id':'tm_id'})
    origins=pd.concat([pd.read_csv(root/NEW/'dane'/CASE/'zbiory'/r/'testowy/X_tm.csv.gz',usecols=KEY+['tm_kraj_urodzenia']) for r in ROLES])
    short=short.merge(ids,on='tm_id',validate='one_to_one').merge(origins,on=KEY,validate='one_to_one')
    assert len(short)==10 and short.date_of_birth_salimt.eq(short.date_of_birth_dcaribou).all()
    # Biographical checks for the table only, from the signing announcement (Ivanovic) and RTP (Fernandes).
    short['tm_kraj_urodzenia']=short.tm_kraj_urodzenia.fillna(short.tm_id.map({548028:'Austria',906329:'Guinea-Bissau'}))
    assert short.tm_kraj_urodzenia.notna().all()
    short['age']=[d.year-b.year-((d.month,d.day)<(b.month,b.day)) for d,b in zip(pd.to_datetime(short.transfer_date),pd.to_datetime(short.date_of_birth_salimt))]
    short['surname']=short.player.str.split(' ',n=1).str[1]
    short['short']=short.player.str[0]+'. '+short.surname
    short['sort_key']=short.surname.map(lambda x:unicodedata.normalize('NFKD',x).encode('ascii','ignore').lower())
    return short.sort_values('sort_key')
