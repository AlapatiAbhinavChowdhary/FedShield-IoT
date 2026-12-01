"""Run in Colab after mounting Drive. Does not retrain or refit anything."""
from pathlib import Path
import json, shutil, hashlib, importlib.metadata
import pandas as pd
import numpy as np
from google.colab import drive, files

drive.mount('/content/drive')
base=Path('/content/drive/MyDrive/FL_IoT_Research')
research=base/'research_split'
out=Path('/content/fedshield_artifacts')
out.mkdir(exist_ok=True)
paths=[base/'metadata.json',research/'corrected_preprocessor.joblib']
paths += [research/'corrected_experiments'/name for name in ['A_FedAvg_round_2.pth','B_FedProx_round_3.pth','C_FedAvg_Weighted_round_3.pth','D_FedProx_Weighted_round_3.pth']]
paths += [research/'minority_experiment'/'E_FedAvg_MinoritySampling_round_3.pth']
missing=[str(p) for p in paths if not p.exists()]
assert not missing, 'Required artifacts missing:\n'+'\n'.join(missing)
for path in paths: shutil.copy2(path,out/path.name)
# Export authentic raw rows. Balanced selection is for presentation, not evaluation.
x=pd.read_pickle(base/'X_test.pkl')
y=np.load(base/'y_test.npy')
assert len(x)==len(y)
classes=json.loads((base/'metadata.json').read_text())['classes']
rng=np.random.default_rng(42)
indices=np.concatenate([rng.choice(np.flatnonzero(y==i),size=min(100,int((y==i).sum())),replace=False) for i in range(5)])
rng.shuffle(indices)
replay=x.iloc[indices].copy()
replay['ground_truth']=[classes[int(i)] for i in y[indices]]
replay.to_csv(out/'replay.csv',index=False)
replay.drop(columns='ground_truth').head(20).to_csv(out/'example_upload.csv',index=False)
references={}
for key,name in zip('ABCDE',['fedavg','fedprox','weighted_fedavg','weighted_fedprox','minority_aware_fedavg']):
    saved=research/'corrected_experiments'/f'{name}_test_predictions.npy'
    if saved.exists():
        predictions=np.load(saved)
        assert len(predictions)==len(y)
        references[key]=[classes[int(v)] for v in predictions[indices[:20]]]
(out/'reference_predictions.json').write_text(json.dumps(references,indent=2))
versions={p:importlib.metadata.version(p) for p in ['torch','numpy','pandas','scikit-learn','joblib']}
(out/'export_versions.json').write_text(json.dumps(versions,indent=2))
manifest={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in out.iterdir() if p.is_file() and p.name!='sha256.json'}
(out/'sha256.json').write_text(json.dumps(manifest,indent=2))
archive=shutil.make_archive('/content/fedshield_artifacts','zip',out)
print('Exported original checkpoints, corrected preprocessing, metadata and 500 authentic held-out rows. No training performed.')
files.download(archive)
