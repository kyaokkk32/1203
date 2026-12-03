"""Freeze expanded sender selector after all 200 validation images finish."""
from pathlib import Path
import json,sys
import audit
H=audit.HERE
original=audit.candidate_pool

def pool(split,i):
    out=original(split,i)
    p=H/'cache'/split/(i+'.json')
    if p.exists():
        for n,r in enumerate(json.loads(p.read_text())['states']):
            out.append({**r,'side':256,'model':0,'family':'compact','candidate':f'new:{n}','method':f'cumulative_{r["policy"]}'})
    return out

def run():
    phase=sys.argv[1]
    assert len(list((H/'cache'/'val').glob('*.json')))==200,'finish 200 val before freezing expanded selector'
    if phase=='freeze':
        from collections import defaultdict
        totals=defaultdict(int)
        for file in (H/'cache'/'val').glob('*.json'):
            for r in json.loads(file.read_text())['states']:
                if r['cap'] in [2,4,6,8] and r['match']=='matched':
                    totals[r['policy'],r['group']]+=r['tp']
        fixed={policy:max([8,32],key=lambda group:totals[policy,group]) for policy in ['global','spatial','hybrid']}
        profile=dict(by_policy=fixed,selection='200 val summed TP at matched 2/4/6/8; fixed before test')
        profile_path=H/'frozen_progressive.json'
        if profile_path.exists():assert json.loads(profile_path.read_text())==profile
        else:profile_path.write_text(json.dumps(profile,indent=2))
        import rank_cached
        rank_cached.candidate_pool=pool
        # Separate named artifacts for the expanded roster, preserving earlier historical work.
        source=Path(rank_cached.__file__).read_text().replace("'frozen_ranker.json'","'frozen_expanded_ranker.json'").replace("'ranker_selected.csv'","'expanded_ranker_selected.csv'").replace("historical measured 256px states; new compact paths excluded","historical 256px states plus completed new compact cumulative paths")
        scope=dict(rank_cached.__dict__);exec(compile(source,'expanded_ranker','exec'),scope);scope['candidate_pool']=pool;scope['run']()
    elif phase=='diagnostic':
        audit.candidate_pool=pool
        audit.run()
if __name__=='__main__':run()
