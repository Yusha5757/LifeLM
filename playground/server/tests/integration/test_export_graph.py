"""Real Transformer fixture, random weights, not the owner's trained model."""
import torch
import pytest
from tools.export_onnx import CachedGraph
from lifelm_v02_week_3.transformer import LifeLMGPT

@pytest.fixture(scope='module')
def graph():
    torch.manual_seed(7)
    return CachedGraph(LifeLMGPT(dict(vocab_size=32,d_model=16,num_heads=2,transformer_blocks=2,context_length=16)).eval())

@pytest.mark.parametrize('length',[1,2,7,16])
def test_tensor_only_prefill_matches_reference(graph,length):
    ids=torch.arange(length).reshape(1,-1)%32;cache=graph.empty_cache()
    with torch.inference_mode():
        logits,k,v=graph(ids,cache,cache);ref,past=graph.model(ids,last_token_only=True,use_cache=True,use_precomputed_rope=True)
        torch.testing.assert_close(logits,ref.reshape(1,-1),atol=2e-6,rtol=2e-6)
        torch.testing.assert_close(k,torch.stack([p[0] for p in past]),atol=2e-6,rtol=2e-6)
        torch.testing.assert_close(v,torch.stack([p[1] for p in past]),atol=2e-6,rtol=2e-6)

def test_tensor_only_cached_decode_matches_reference(graph):
    ids=torch.tensor([[3,7,1]]);k=v=graph.empty_cache()
    with torch.inference_mode():
        logits,k,v=graph(ids,k,v)
        for i in range(13):
            token=logits.argmax(-1).reshape(1,1);ids=torch.cat((ids,token),dim=1);logits,k,v=graph(token,k,v)
            ref=graph.model(ids,last_token_only=True,use_precomputed_rope=True)
            torch.testing.assert_close(logits,ref.reshape(1,-1),atol=2e-6,rtol=2e-6)
            assert k.shape[3]==v.shape[3]==ids.shape[1]
