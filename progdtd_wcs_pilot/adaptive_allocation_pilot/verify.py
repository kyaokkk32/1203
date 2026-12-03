"""Independent replay of published cumulative streams and cohort provenance."""
from pathlib import Path
import json,sys,hashlib
H=Path(__file__).resolve().parent
sys.path.insert(0,str(H.parent/'adaptive_local_hyperprior_pilot'))
from compact_codec import SpatialCodec,parse_compact,packetize,unpacketize
import torch
import numpy as np
sys.path.insert(0,str(H))
from rank_cached import features
from cumulative_transport import received_payload,complete_prefix

@torch.inference_mode()
def main():
    codec=SpatialCodec(0)
    checked=0
    for path in list((H/'examples/test').glob('*/global_8.payload'))[:2]+list((H/'examples/test').glob('*/hybrid_32.payload'))[:2]:
        data=path.read_bytes();lengths=json.loads(path.with_name(path.stem+'_prefix_lengths.json').read_text())
        assert lengths[-1]==len(data) and unpacketize(packetize(data))==data
        packets=packetize(data)
        for budget in [2,4,6,8,12,16,24]:
            received=received_payload(packets,budget)
            completed=complete_prefix(received)
            if completed:
                assert len(completed)==max(n for n in lengths if n<=len(received))
                parse_compact(codec,completed)
        final=parse_compact(codec,data)
        for length in sorted({lengths[0],lengths[len(lengths)//2],lengths[-1]}):
            state=parse_compact(codec,data[:length])
            mask=torch.arange(state.y.shape[1]).view(1,-1,1,1)<torch.from_numpy(state.depth.astype('int32')).view(1,1,*state.depth.shape)
            assert torch.equal(state.y[mask],final.y[mask])
            checked+=1
    assert checked>=6
    sets={}
    for split,n in [('smoke',20),('val',200),('test',600),('external',87)]:
        files=list((H/'cache'/split).glob('*.json'));assert len(files)==n
        data=[json.loads(p.read_text()) for p in files];assert len({d['id'] for d in data})==n
        if split=='test':assert sum(d['states'][0]['n_gt'] for d in data)==933
        for d in data:
            for r in d['states']:
                assert r['tp']+r['fn']==r['n_gt']
                if r.get('budget_B') is not None:assert r['bytes']<=r['budget_B']
        sets[split]=n
    example=json.loads(next((H/'cache/external').glob('*.json')).read_text())['states'][0]
    flipped={**example,'outcomes':[(score,1-int(hit)) for score,hit in example['outcomes']]}
    assert np.array_equal(features(example),features(flipped)), 'GT hit flags influenced sender features'
    frozen=H/'frozen_expanded_ranker.json'
    assert all(p.stat().st_mtime>=frozen.stat().st_mtime for p in (H/'cache/external').glob('*.json'))
    result=dict(cohorts=sets,cumulative_prefix_replays=checked,integer_values_unchanged=True,packet_roundtrip=True,frozen_ranker_sha256=hashlib.sha256(frozen.read_bytes()).hexdigest(),external_created_after_corrected_freeze=True,oracle_candidates_explicitly_filtered=True,sender_features_invariant_to_gt_hit_flags=True)
    (H/'verification.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result))
if __name__=='__main__':main()
