import importlib,json
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
api=importlib.import_module('backend.app')

@pytest.fixture
def client(tmp_path,monkeypatch):
    monkeypatch.setattr(api,'ART',tmp_path)
    api.cache.clear()
    yield TestClient(api.app)
    api.cache.clear()

def test_missing_weights_never_fake_predictions(client):
    assert client.get('/api/health').json()['live_capture'] is False
    assert not any(m['ready'] for m in client.get('/api/models').json()['models'])
    response=client.post('/api/predict',files={'file':('a.csv','x\n1\n','text/csv')})
    assert response.status_code==503
    assert 'rows' not in response.json()
    assert client.get('/api/replay').status_code==503

def test_csv_validation(client):
    assert client.post('/api/predict',files={'file':('a.csv','x,x\n1,2\n')}).status_code==422
    assert client.post('/api/predict',files={'file':('a.csv','x\n')}).status_code==422
    assert client.post('/api/predict',files={'file':('a.csv',b'a'*(5*1024*1024+1))}).status_code==413
    assert client.get('/api/replay?offset=-1').status_code==422

def test_real_torch_pipeline_with_test_only_artifacts(client):
    # Random weights below are exclusively an isolated test fixture, never shipped as research weights.
    import torch,joblib
    from backend.model import FTTransformer
    from sklearn.compose import ColumnTransformer
    from sklearn.preprocessing import StandardScaler,OrdinalEncoder
    cols=[f'n{i}' for i in range(33)]+['flgs','proto','state']
    frame=pd.DataFrame([[float(i) for i in range(33)]+['e','tcp','CON']]*3,columns=cols)
    pre=ColumnTransformer([('num',StandardScaler(),cols[:33]),('cat',OrdinalEncoder(handle_unknown='use_encoded_value',unknown_value=-1),cols[33:])]).fit(frame)
    meta={'classes':api.CLASSES,'feature_names':cols,'numerical_columns':cols[:33],'categorical_columns':cols[33:]}
    (api.ART/'metadata.json').write_text(json.dumps(meta))
    joblib.dump(pre,api.ART/'corrected_preprocessor.joblib')
    torch.manual_seed(42)
    model=FTTransformer().eval()
    torch.save(model.state_dict(),api.ART/api.CHECKPOINTS['E'])
    response=client.post('/api/predict?model=E',files={'file':('a.csv',frame.to_csv(index=False))})
    assert response.status_code==200,response.text
    rows=response.json()['rows']
    with torch.inference_mode(): expected=model(torch.tensor(pre.transform(frame),dtype=torch.float32)).softmax(1).numpy()
    assert len(rows)==3
    np.testing.assert_allclose(list(rows[0]['probabilities'].values()),expected[0],rtol=1e-5)
    assert sum(rows[0]['probabilities'].values())==pytest.approx(1)
    assert client.get('/api/models').json()['models'][4]['ready']
    assert client.post('/api/predict?model=A',files={'file':('a.csv',frame.to_csv(index=False))}).status_code==503
    assert client.post('/api/predict?model=Z',files={'file':('a.csv',frame.to_csv(index=False))}).status_code==400
    assert client.post('/api/predict',files={'file':('a.csv','x\n1\n')}).status_code==422
    bad=frame.copy();bad.iloc[0,0]='invalid'
    assert client.post('/api/predict',files={'file':('a.csv',bad.to_csv(index=False))}).status_code==422
    frame['ground_truth']='Normal';frame.to_csv(api.ART/'replay.csv',index=False)
    replay=client.get('/api/replay?model=E&offset=1&limit=2').json()
    assert replay['done'] and replay['next_offset']==3
    assert replay['rows'][0]['row']==2 and replay['rows'][0]['ground_truth']=='Normal'
    assert client.get('/api/replay?model=E&offset=3').json()['rows']==[]

def test_research_evidence():
    import base64
    data=json.loads((api.ROOT/'public/research/results.json').read_text())
    notebook=json.loads((api.ROOT/'Research2.ipynb').read_text(encoding='utf-8'))
    assert sum(data['supports'])==data['test_samples']==270869
    assert data['models'][1]['accuracy']==99.0619
    assert data['models'][4]['theft']==.0347
    pngs=[o['data']['image/png'] for o in notebook['cells'][92]['outputs'] if 'image/png' in o.get('data',{})]
    for letter,png in zip('ABCDE',pngs):
        assert (api.ROOT/f'public/research/{letter}.png').read_bytes()==base64.b64decode(''.join(png))
