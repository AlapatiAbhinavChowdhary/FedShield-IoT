"""After installing the Drive export, compare local inference to saved test predictions."""
import sys,json,hashlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import pandas as pd
from backend.app import ART,predict,CHECKPOINTS
manifest=json.loads((ART/'sha256.json').read_text())
for name,digest in manifest.items():
    path=ART/name
    if path.parent.resolve()!=ART.resolve(): raise ValueError('Invalid manifest path')
    assert hashlib.sha256(path.read_bytes()).hexdigest()==digest, f'Checksum mismatch: {name}'
references=json.loads((ART/'reference_predictions.json').read_text())
frame=pd.read_csv(ART/'example_upload.csv')
for model in CHECKPOINTS:
    if not (ART/CHECKPOINTS[model]).exists():
        print(model,'SKIPPED: checkpoint absent')
        continue
    rows=predict(frame,model)
    if model not in references:
        print(model,'Loaded and inferred; notebook prediction parity UNVERIFIED (reference absent)')
        continue
    actual=[r['prediction'] for r in rows]
    assert actual==references[model], f'{model}: predictions differ from saved notebook outputs; investigate versions/preprocessing before presenting'
    print(model,': all',len(actual),'predictions match saved notebook outputs')
