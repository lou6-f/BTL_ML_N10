"""Exercise notebook 04 with deliberately misleading test scores. No real model is overwritten."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import pandas as pd
import numpy as np
import joblib
from src.evaluation import compute_regression_metrics

class Predictor:
    def __init__(self, value):
        self.value=value

    def predict(self, texts):
        return np.full(len(texts), self.value)

def check():
    source = json.loads(next(Path('notebooks').glob('04*.ipynb')).read_text(encoding='utf-8'))
    cell=next(''.join(c['source']) for c in source['cells'] if 'winner = ds_val' in ''.join(c['source']))
    val=pd.read_csv('results/metrics.csv')
    val=val[(val.task=='regression') & (val.split=='val')]
    for test_rating in [1,5]:
        fake=pd.DataFrame({'review_text':['first','second'],'rating':[test_rating,3]})
        models={(r.dataset,r.model,r.params):(Predictor(3 if r.model=='Ridge Regression' else (5 if r.model=='Linear Regression' else 1)),1) for r in val.itertuples()}
        with TemporaryDirectory() as folder:
            env=dict(pd=pd,np=np,compute_regression_metrics=compute_regression_metrics,
                     MODELS_DIR=Path(folder),load_dataset_splits=lambda d:(None,None,fake),
                     DATASETS=[('Amazon','amazon'),('Clothing','clothing')],val_summary=val,
                     trained_models=models,joblib=joblib,all_rows=[],display=lambda x:None,
                     save_metrics_rows=lambda x:None)
            exec(cell.split('save_metrics_rows(all_rows)')[0],env)
            for ds in ['amazon','clothing']:
                assert joblib.load(Path(folder)/f'best_regressor_{ds}.joblib').value==3
                assert env['best_test_preds'][ds.title()][1:3]==('Ridge Regression','alpha=1')
    print('Selection independent of test ranking: OK')

if __name__=='__main__':
    check()
