import json
from pathlib import Path
import pytest
from tools.stage_public_browser import require_public_build, inventory, check_evidence

def marker(tmp_path, private='false', browser='true'):
    (tmp_path/'build-info.json').write_text(json.dumps({'format':'lifelm-build-info/1','VITE_BROWSER_APP':browser,'VITE_PRIVATE_BROWSER':private}))
    (tmp_path/'index.html').write_text('<html>LifeLM</html>')

def test_build_identity_requires_public_actual_flags(tmp_path):
    marker(tmp_path,private='true')
    with pytest.raises(ValueError,match='not public'):require_public_build(tmp_path)
    marker(tmp_path,browser='false')
    with pytest.raises(ValueError,match='not public'):require_public_build(tmp_path)
    marker(tmp_path)
    assert set(require_public_build(tmp_path))=={'build-info.json','index.html'}

@pytest.mark.parametrize('value',[b'/private-catalog.json',b'/research-preview.json',b'/private-reference.json',b'Attach private export',b'Private browser verification',b'/home/another_user/secret',b'/Users/anyone/secret',b'C:\\Users\\user\\secret',b'hf_'+b'X'*32])
def test_release_scans_content_not_only_names(tmp_path,value):
    marker(tmp_path);(tmp_path/'app.js').write_bytes(value)
    with pytest.raises(ValueError):require_public_build(tmp_path)

def test_scan_rejects_private_payload_even_under_nonprivate_filename(tmp_path):
    marker(tmp_path);(tmp_path/'app.js').write_text('console.log("/private-reference.json")')
    with pytest.raises(ValueError,match='Private build content'):inventory(tmp_path)

def test_scan_rejects_weights_file(tmp_path):
    marker(tmp_path);(tmp_path/'model.onnx.data').write_bytes(b'a')
    with pytest.raises(ValueError):inventory(tmp_path)
