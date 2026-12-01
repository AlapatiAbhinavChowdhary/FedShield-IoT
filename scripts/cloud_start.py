"""Optional trusted model bundle download, then start the same-origin app."""
import hashlib
import io
import os
from pathlib import Path
import sys
import urllib.request
import zipfile

ALLOWED = {'metadata.json', 'corrected_preprocessor.joblib', 'replay.csv',
           'example_upload.csv', 'reference_predictions.json', 'sha256.json',
           'A_FedAvg_round_2.pth', 'B_FedProx_round_3.pth',
           'C_FedAvg_Weighted_round_3.pth', 'D_FedProx_Weighted_round_3.pth',
           'E_FedAvg_MinoritySampling_round_3.pth'}

def install_bundle(payload, expected_hash, target):
    if hashlib.sha256(payload).hexdigest() != expected_hash.lower():
        raise ValueError('Artifact bundle checksum mismatch')
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        entries=archive.infolist()
        if len({i.filename for i in entries}) != len(entries):
            raise ValueError('Duplicate bundle entries')
        if any(i.filename not in ALLOWED for i in entries):
            raise ValueError('Unexpected bundle files; use package_models.py')
        if sum(i.file_size for i in entries)>100*1024*1024:
            raise ValueError('Expanded artifact bundle exceeds 100 MB')
        # Validate every member before writing any files. No archive paths are extracted.
        contents={i.filename:archive.read(i) for i in entries}
    target.mkdir(parents=True,exist_ok=True)
    for name, content in contents.items():
        (target/name).write_bytes(content)

def main():
    url=os.getenv('ARTIFACTS_URL')
    if url:
        if not url.startswith('https://'):
            raise ValueError('ARTIFACTS_URL must use HTTPS')
        expected=os.environ['ARTIFACTS_SHA256']
        try:
            with urllib.request.urlopen(url,timeout=120) as response:
                if not response.geturl().startswith('https://'):
                    raise ValueError('HTTPS required after redirects')
                payload=response.read(100*1024*1024+1)
            if len(payload)>100*1024*1024:
                raise ValueError('Artifact bundle exceeds 100 MB')
            install_bundle(payload,expected,Path(os.getenv('FEDSHIELD_ARTIFACTS','/app/artifacts')))
        except Exception:
            # Do not print signed download URLs or access tokens in logs.
            raise RuntimeError('Model download failed. Check the URL, expiry, checksum and ZIP contents.') from None
        print('Verified model bundle installed.')
    else:
        print('No artifact URL configured; using local artifacts or labeled demo mode.')
    port=str(int(os.getenv('PORT','10000')))
    os.execv(sys.executable,[sys.executable,'-m','uvicorn','backend.app:app','--host','0.0.0.0','--port',port,'--workers','1'])

if __name__=='__main__':
    main()
