from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
ROOT=Path(__file__).resolve().parents[1]
target=ROOT.parent/'FedShield-IoT-presentation.zip'
top=['README.md','Research2.ipynb','requirements.txt','requirements-tested.txt','package.json','package-lock.json','vite.config.js','index.html','start.ps1','.gitignore']
folders=['backend','src','public','scripts','tests','dist']
with ZipFile(target,'w',ZIP_DEFLATED) as z:
    for name in top:
        p=ROOT/name
        if p.exists(): z.write(p,'FedShield-IoT/'+name)
    for folder in folders:
        for p in (ROOT/folder).rglob('*'):
            if p.is_file() and '__pycache__' not in p.parts:
                z.write(p,'FedShield-IoT/'+p.relative_to(ROOT).as_posix())
    z.writestr('FedShield-IoT/artifacts/.gitkeep','')
print(target)
