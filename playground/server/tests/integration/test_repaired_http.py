"""Actual ASGI routes/lifecycle with explicitly synthetic generation."""
import json, time, uuid
import pytest
from fastapi.testclient import TestClient
from playground.server.lifelm_server import main

@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(main.settings,'LIFELM_ENGINE','fake')
    monkeypatch.setattr(main.settings,'LIFELM_MODE','local')
    monkeypatch.setattr(main.settings,'LIFELM_IP_HASH_SALT_FILE',str(tmp_path/'salt'))
    monkeypatch.setattr(main.settings,'LIFELM_MAINTENANCE_FILE',str(tmp_path/'maintenance'))
    with TestClient(main.app) as c: yield c

def body(**kw):
    return {'contract_version':'1.0.0','mode':'single','panes':[{'pane_id':'a','model_id':'final','config':{},'input':'hello','history':[]}],**kw}

def events(client, accepted, cursor=None):
    h={'X-Run-Secret':accepted['run_secret']}
    if cursor is not None: h['Last-Event-ID']=str(cursor)
    r=client.get(accepted['events_url'],headers=h)
    assert r.status_code==200,r.text
    return [(x.splitlines()[1][7:],json.loads(x.splitlines()[2][6:])) for x in r.text.strip().split('\n\n') if x.startswith('id: ')]

def test_real_routes(client):
    for path in ['/','/v1/health','/v1/ready','/v1/meta','/v1/models','/v1/models/final','/v1/config/schema','/v1/config/defaults','/v1/presets','/v1/queue']:
        assert client.get(path).status_code==200,path
    assert client.get('/v1/does-not-exist').status_code==404
    assert client.get('/v1/does-not-exist').json()['error']['code']=='not_found'

def test_run_stream_snapshot_and_ownership(client):
    r=client.post('/v1/runs',json=body()); assert r.status_code==202,r.text
    a=r.json(); assert client.get(a['snapshot_url']).status_code==404
    assert client.get(a['events_url'],headers={'X-Run-Secret':'wrong'}).status_code==404
    ev=events(client,a); names=[x[0] for x in ev]
    assert names[:2]==['run.accepted','run.started']
    assert names[-1]=='run.completed' and names.count('pane.completed')==1
    assert [d['seq'] for _,d in ev]==list(range(1,len(ev)+1))
    reconstructed=''
    for n,d in ev:
        if n=='pane.delta': reconstructed=reconstructed[:d['text_offset']]+d['text']
        if n=='pane.completed': assert d['final_text']==reconstructed
    h={'X-Run-Secret':a['run_secret']}; snapshot=client.get(a['snapshot_url'],headers=h).json()
    assert snapshot['state']=='completed' and snapshot['last_seq']==len(ev)
    assert events(client,a,len(ev))==[]
    assert events(client,a,len(ev)-1)==ev[-1:]
    assert client.get('/v1/queue').json()['active']==0

def test_invalid_runs_never_leak_queue(client):
    for bad in [body(mode='bogus'),body(panes=[]),body(panes=[{**body()['panes'][0],'model_id':'unknown'}]),body(panes=[{**body()['panes'][0],'config':{'device':'cuda'}}])]:
        assert client.post('/v1/runs',json=bad).status_code in (404,422)
        assert client.get('/v1/queue').json()['queued']==0
    assert client.post('/v1/runs',content=b'{"mode":"single","mode":"compare"}').status_code==422
    assert client.post('/v1/runs',content=b' '*65537).status_code==413
    assert client.post('/v1/runs',content=b'{"a":NaN}').status_code==422

def test_retry_ownership_and_payload(client):
    b=body(client_request_id=str(uuid.uuid4())); h={'X-Client-Retry-Secret':'a'*32}
    assert client.post('/v1/runs',json=b).status_code==422
    r=client.post('/v1/runs',json=b,headers=h);assert r.status_code==202,r.text
    assert client.post('/v1/runs',json=b,headers=h).json()==r.json()
    assert client.post('/v1/runs',json=b,headers={'X-Client-Retry-Secret':'b'*32}).status_code==409
    b['panes'][0]['input']='different';assert client.post('/v1/runs',json=b,headers=h).status_code==409
    events(client,r.json())

def test_cancel_and_cleanup(client):
    main.runtime.set_slow_factor(10)
    r=client.post('/v1/runs',json=body());assert r.status_code==202,r.text
    a=r.json(); h={'X-Run-Secret':a['run_secret']}
    assert client.delete(a['snapshot_url'],headers=h).status_code==200
    ev=events(client,a);assert ev[-1][0]=='run.cancelled'
    assert client.get('/v1/queue').json()['active']==0


def test_compare_sequential(client):
    a=body()['panes'][0]; b={**a,'pane_id':'b','model_id':'base','input':'second'}
    r=client.post('/v1/runs',json=body(mode='compare',panes=[a,b]));assert r.status_code==202,r.text
    ev=events(client,r.json()); endings=[d['pane_id'] for n,d in ev if n=='pane.completed']; assert endings==['a','b']
