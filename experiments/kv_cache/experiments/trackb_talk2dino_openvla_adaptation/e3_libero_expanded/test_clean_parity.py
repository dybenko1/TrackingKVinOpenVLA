import sys
from pathlib import Path
import torch
SRC=Path(__file__).resolve().parent
sys.path.insert(0,str(SRC))
from train import scores


def test_batched_clean_matches_official_talk2dino():
    root=SRC.parents[4]
    sys.path.insert(0,str(root))
    import experiments.kv_cache
    experiments.kv_cache.__path__.append(str(root/'experiments/kv_cache'))
    import experiments.kv_cache.experiments
    experiments.kv_cache.experiments.__path__.append(str(root/'experiments/kv_cache/experiments'))
    from experiments.kv_cache.experiments.trackb_talk2dino_native.model import Talk2DINOProjection, talk2dino_maps
    torch.manual_seed(11);projection=Talk2DINOProjection().eval()
    patch=torch.randn(2,256,1024);attn=torch.randn(2,16,256);text=torch.randn(2,4,512)
    valid=torch.tensor([[1,1,1,0],[1,1,0,0]],dtype=torch.bool)
    _,raw,clean=scores(None,projection,patch,attn,text,valid)
    for b in range(2):
        q=int(valid[b].sum())
        official=talk2dino_maps(patch[b],attn[b],text[b,:q],projection,lambda_bg=.2)
        assert torch.allclose(raw[b,:q],official['raw_soft'],atol=1e-7,rtol=1e-6)
        assert torch.allclose(clean[b,:q],official['cleaned'],atol=1e-7,rtol=1e-6)
    # Padding queries must not influence valid categories' global min/max.
    changed=text.clone();changed[0,3]=torch.randn(512)
    _,_,clean_changed=scores(None,projection,patch,attn,changed,valid)
    assert torch.allclose(clean[0,:3],clean_changed[0,:3],atol=1e-7,rtol=1e-6)


if __name__=='__main__':
    test_batched_clean_matches_official_talk2dino();print('Talk2DINO CLEAN parity passed')
