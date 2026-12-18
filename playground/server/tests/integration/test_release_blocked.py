import subprocess,sys,json
from pathlib import Path

def test_unverified_public_build_fails_closed():
    result=subprocess.run([sys.executable,'tools/public_release_guard.py'],capture_output=True,text=True)
    assert result.returncode==2 and 'BLOCKED' in result.stderr
    assert not Path('release/public-dist').exists()

def test_supplied_approval_template_does_not_approve_anything():
    template=json.loads(Path('release/approvals.template.json').read_text())
    assert template['public_launch']['approved'] is False
    assert template['browser_runtime']['approved'] is False
    assert all(not template[k] for k in ['models','research','copy_blocks','knowledge','reviewed_build_files'])
    assert all(not m['approved_for_public'] for m in json.loads(Path('playground/registry/registry.json').read_text())['models'])
    assert json.loads(Path('playground/research/data/manifest.json').read_text())['approved'] is False
