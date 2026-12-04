"""Render audited R/ggplot2 data through tikzDevice and pdfLaTeX."""
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

NAMES=('sources','horizons','importance','fee-scatter','local-shap','learning')

def statistical_figures(out):
    here=Path(__file__).resolve().parent
    with TemporaryDirectory() as tmp:
        folder=Path(tmp)
        for key in ('source-contrasts','horizons','importance','fee-points','local-shap','learning'):
            (folder/(key+'.csv')).write_text(out[key+'.csv'])
        env=os.environ.copy()
        env.update(PATH='/Library/TeX/texbin:'+env['PATH'],SOURCE_DATE_EPOCH='946684800',FORCE_SOURCE_DATE='1')
        p=subprocess.run(['Rscript','--vanilla',str(here/'stat_plots.R'),tmp],env=env,capture_output=True,text=True,cwd=tmp)
        if p.returncode:raise RuntimeError((p.stdout+p.stderr)[-4500:])
        return {key+'.pdf':(folder/(key+'.pdf')).read_bytes() for key in NAMES}
