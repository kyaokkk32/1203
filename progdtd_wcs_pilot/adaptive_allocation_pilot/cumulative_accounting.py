"""Charge all physically received bytes, including buffered incomplete records."""
from audit import *

def main():
    fixed=load(HERE/'frozen_progressive.json')['by_policy']
    output=[]
    for split in ['val','test']:
        for p in (HERE/'cache'/split).glob('*.json'):
            d=load(p)
            for policy,group in fixed.items():
                trace=next(a['trace'] for a in d['audit'] if a['policy']==policy and a['group']==group)
                full=trace[-1]['payload_B']
                for cap in CAPS:
                    candidates=[r for r in d['states'] if r['policy']==policy and r['group']==group and r['cap']==cap and r['match']=='packet']
                    if not candidates:continue
                    r=candidates[0]
                    received=min(full,cap*392)
                    output.append({**{k:v for k,v in r.items() if not isinstance(v,(list,dict))},'split':split,'image_id':d['id'],'camera':d['camera'],'decoded_prefix_B':r['bytes'],'bytes':received,'wire_bytes':400*math.ceil(received/392),'buffered_incomplete_B':received-r['bytes'],'full_stream_B':full})
    save('fixed_order_physical_per_image.csv',output)
    grouped=defaultdict(list)
    for r in output:grouped[r['split'],r['policy'],r['cap']].append(r)
    summary=[]
    for (split,policy,cap),rs in grouped.items():
        summary.append(dict(split=split,policy=policy,cap=cap,images=len(rs),recall=sum(r['tp'] for r in rs)/sum(r['n_gt'] for r in rs),payload_B=np.mean([r['bytes'] for r in rs]),wire_B=np.mean([r['wire_bytes'] for r in rs]),buffered_B=np.mean([r['buffered_incomplete_B'] for r in rs])))
    save('fixed_order_physical_summary.csv',summary)
if __name__=='__main__':main()
