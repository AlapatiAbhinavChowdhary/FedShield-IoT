"""Extract saved evidence without executing notebook training cells."""
import base64, json, pathlib, re, hashlib
ROOT = pathlib.Path(__file__).resolve().parents[1]
nb = json.loads((ROOT/'Research2.ipynb').read_text(encoding='utf-8'))
out = ROOT/'public'/'research'
out.mkdir(parents=True, exist_ok=True)
names = ['FedAvg','FedProx','Weighted FedAvg','Weighted FedProx','Minority-aware FedAvg']
text = ''.join(''.join(o.get('text',[])) for o in nb['cells'][90]['outputs'])
models=[]
for i,name in enumerate(names):
    match=re.search(r'^\s*'+re.escape(name)+r'\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)',text,re.M)
    assert match, name
    row=dict(zip(['accuracy','precision','recall','f1','normal','theft','theft_f1'],map(float,match.groups())))
    models.append(dict(id=chr(65+i),name=name,**row))
images=[o['data']['image/png'] for o in nb['cells'][92]['outputs'] if 'image/png' in o.get('data',{})]
assert len(images)==5
for model,png in zip(models,images):
    (out/f"{model['id']}.png").write_bytes(base64.b64decode(''.join(png)))
data={'models':models,'classes':['DDoS','DoS','Normal','Reconnaissance','Theft'],'supports':[69948,33968,1909,164727,317],'test_samples':270869,'source':'Research2.ipynb, cells 90 and 92 (zero-based)','notebook_sha256':hashlib.sha256((ROOT/'Research2.ipynb').read_bytes()).hexdigest(),'commit':'f40983f417a8a83013e900ca1de4a58ef3bbd2de'}
(out/'results.json').write_text(json.dumps(data,indent=2))
# Copy the actual model definition, stopping before the notebook's verification code.
source=''.join(nb['cells'][83]['source']).split('# Verify model')[0]
(ROOT/'backend'/'model.py').write_text(source,encoding='utf-8')
print('Extracted 5 result rows, 5 original matrix images, and exact model definition.')
