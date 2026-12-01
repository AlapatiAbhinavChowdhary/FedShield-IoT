"""Build a small deployment ZIP without the full dataset or Drive archive."""
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
import hashlib
from cloud_start import ALLOWED

root=Path(__file__).resolve().parents[1]
target=root.parent/'FedShield-IoT-models.zip'
with ZipFile(target,'w',ZIP_DEFLATED) as archive:
    for name in sorted(ALLOWED):
        path=root/'artifacts'/name
        if not path.exists(): raise FileNotFoundError(path)
        archive.write(path,name)
digest=hashlib.sha256(target.read_bytes()).hexdigest()
target.with_suffix('.sha256.txt').write_text(digest+'\n')
print(target)
print('ARTIFACTS_SHA256='+digest)
