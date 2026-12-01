import hashlib,io,zipfile
from pathlib import Path
import importlib.util
import pytest
spec=importlib.util.spec_from_file_location('cloud_start',Path(__file__).resolve().parents[1]/'scripts/cloud_start.py')
module=importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)

def bundle(name):
    data=io.BytesIO()
    with zipfile.ZipFile(data,'w') as z: z.writestr(name,'{}')
    return data.getvalue()

def test_verified_bundle(tmp_path):
    data=bundle('metadata.json')
    module.install_bundle(data,hashlib.sha256(data).hexdigest(),tmp_path)
    assert (tmp_path/'metadata.json').read_text()=='{}'

def test_reject_wrong_hash_and_archive_paths(tmp_path):
    data=bundle('metadata.json')
    with pytest.raises(ValueError): module.install_bundle(data,'0'*64,tmp_path)
    data=bundle('../metadata.json')
    with pytest.raises(ValueError): module.install_bundle(data,hashlib.sha256(data).hexdigest(),tmp_path)
    assert not list(tmp_path.iterdir())
