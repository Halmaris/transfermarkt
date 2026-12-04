"""Extend the two validation winners with fixed weights initialization and hyperparameters."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

from analyse import NEW, read_json
from direction_model import fit
from player_explanations import med, setup
from transfers_revision import winners

CAP, PATIENCE, DELTA = 80, 10, 0.0001


def run(root, out):
    """Compare epoch budgets using the original training and validation rows only."""
    sys.path.insert(0,str(Path(__file__).resolve().parent))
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


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',required=True,type=Path)
    args=parser.parse_args()
    run(args.root,args.root/'Interpretacja_transferow')
