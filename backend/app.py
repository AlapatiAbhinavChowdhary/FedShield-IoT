"""Offline research console. No packet capture, training, or fabricated predictions."""
from pathlib import Path
import io, json, os, csv, threading, warnings
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, UploadFile, File, Query
from fastapi.staticfiles import StaticFiles

ROOT=Path(__file__).resolve().parents[1]
ART=Path(os.getenv('FEDSHIELD_ARTIFACTS',ROOT/'artifacts'))
CLASSES=['DDoS','DoS','Normal','Reconnaissance','Theft']
CHECKPOINTS=dict(zip('ABCDE',['A_FedAvg_round_2.pth','B_FedProx_round_3.pth','C_FedAvg_Weighted_round_3.pth','D_FedProx_Weighted_round_3.pth','E_FedAvg_MinoritySampling_round_3.pth']))
app=FastAPI(title='FedShield-IoT',version='1.0.0')
cache={}
lock=threading.Lock()

def load_model(model):
    if model not in CHECKPOINTS: raise HTTPException(400,'Unknown model; choose A–E.')
    with lock:
        if model in cache: return cache[model]
        required=[ART/CHECKPOINTS[model],ART/'corrected_preprocessor.joblib',ART/'metadata.json']
        missing=[p.name for p in required if not p.exists()]
        if missing: raise HTTPException(503,'Missing artifacts: '+', '.join(missing))
        try:
            import torch, joblib
            from backend.model import FTTransformer
            metadata=json.loads(required[2].read_text())
            if metadata['classes']!=CLASSES or len(metadata['feature_names'])!=36: raise ValueError('Expected notebook classes and 36 raw features')
            from sklearn.exceptions import InconsistentVersionWarning
            with warnings.catch_warnings():
                warnings.simplefilter('error',InconsistentVersionWarning)
                pre=joblib.load(required[1]) # Administrator-installed trusted artifact only.
            if list(pre.feature_names_in_)!=metadata['feature_names']: raise ValueError('Preprocessor feature order differs from metadata')
            net=FTTransformer()
            net.load_state_dict(torch.load(required[0],map_location='cpu',weights_only=True),strict=True)
            net.eval()
            # Check the fitted transform's dimensionality before advertising readiness.
            probe=pd.DataFrame({col:[0.0] for col in metadata['numerical_columns']})
            for col in metadata['categorical_columns']: probe[col]='__unseen__'
            transformed=pre.transform(probe[metadata['feature_names']]).astype(np.float32)
            if transformed.shape!=(1,36) or not np.isfinite(transformed).all(): raise ValueError('Invalid fitted preprocessing output')
            with torch.inference_mode():
                if not torch.isfinite(net(torch.from_numpy(transformed))).all(): raise ValueError('Non-finite model output')
            cache[model]=(net,pre,metadata)
            return cache[model]
        except Exception as e: raise HTTPException(503,f'Artifact validation failed: {e}') from e

def predict(frame,model):
    net,pre,meta=load_model(model)
    missing=set(meta['feature_names'])-set(frame.columns)
    if missing: raise HTTPException(422,'Missing raw feature columns: '+', '.join(sorted(missing)))
    frame=frame[meta['feature_names']].copy()
    try:
        for col in meta['numerical_columns']:
            frame[col]=pd.to_numeric(frame[col],errors='raise')
        for col in meta['categorical_columns']:
            frame[col]=frame[col].map(lambda v: str(v) if pd.notna(v) else np.nan)
        if np.isinf(frame[meta['numerical_columns']].to_numpy(dtype=float)).any(): raise ValueError('Infinite input values')
        x=pre.transform(frame).astype(np.float32)
        if x.shape[1]!=36 or not np.isfinite(x).all(): raise ValueError('Preprocessed data must be finite with 36 features')
    except Exception as e: raise HTTPException(422,f'Invalid CSV features: {e}') from e
    import torch
    rows=[]
    with torch.inference_mode():
        for start in range(0,len(x),128):
            probs=net(torch.from_numpy(x[start:start+128])).softmax(1).numpy()
            for p in probs:
                idx=int(p.argmax())
                rows.append({'row':len(rows)+1,'prediction':CLASSES[idx],'confidence':float(p[idx]),'probabilities':dict(zip(CLASSES,map(float,p)))})
    return rows

@app.get('/api/health')
def health(): return {'status':'ok','live_capture':False}

@app.get('/api/models')
def models():
    result=[]
    for key in CHECKPOINTS:
        try:
            load_model(key)
            result.append({'id':key,'ready':True,'reason':'Validated checkpoint and preprocessing loaded'})
        except HTTPException as e: result.append({'id':key,'ready':False,'reason':e.detail})
    return {'models':result,'replay_available':(ART/'replay.csv').exists(),'live_capture':False}

@app.get('/api/schema')
def schema(model:str='E'):
    _,_,meta=load_model(model)
    return meta

@app.post('/api/predict')
async def upload(model:str='E',file:UploadFile=File(...)):
    payload=await file.read(5*1024*1024+1)
    if len(payload)>5*1024*1024: raise HTTPException(413,'Maximum CSV size is 5 MB.')
    try:
        content=payload.decode('utf-8-sig')
        header=next(csv.reader(io.StringIO(content)))
        header=[v.strip() for v in header]
        if len(header)!=len(set(header)): raise ValueError('Duplicate column names')
        frame=pd.read_csv(io.StringIO(content))
        frame.columns=frame.columns.str.strip()
    except Exception as e: raise HTTPException(422,f'Cannot read CSV: {e}') from e
    if not 1<=len(frame)<=2000: raise HTTPException(422,'Upload between 1 and 2,000 records.')
    rows=predict(frame,model)
    return {'mode':'inference','source':'Uploaded CSV; not live network traffic','model':model,'rows':rows}

@app.get('/api/replay')
def replay(model:str='E',offset:int=Query(0,ge=0),limit:int=Query(10,ge=1,le=50)):
    path=ART/'replay.csv'
    if not path.exists(): raise HTTPException(503,'Export replay.csv from held-out X_test.pkl using the Colab export script.')
    frame=pd.read_csv(path)
    part=frame.iloc[offset:offset+limit]
    rows=predict(part,model) if len(part) else []
    for i,row in enumerate(rows):
        row['row']=offset+i+1
        if 'ground_truth' in part: row['ground_truth']=str(part.iloc[i]['ground_truth'])
    return {'mode':'inference','source':'Held-out dataset replay; not live traffic','model':model,'rows':rows,'next_offset':offset+len(rows),'total':len(frame),'done':offset+len(rows)>=len(frame)}

if (ROOT/'dist').exists(): app.mount('/',StaticFiles(directory=ROOT/'dist',html=True),name='dashboard')
