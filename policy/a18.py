"""Only first-turn, menu-certified actions. Independent predicates."""
from batch_decider import rule
def propose(s,choice,local):
    if s['turn']!=1 or len(s['trays'])!=1:return
    t=s['trays'].get('T1',{})
    if t.get('capacity')!=[10,10] or t['quota']!=20 or t['verified'] or any(t['seen_columns']):return
    by={m['id']:m for m in s['transfers']}
    if choice not in by:return
    a=by[choice];n=a['n'];runs=s['seen_source_runs']
    if n<6 or a['lane_used']:return
    ref=rule(s)
    # Avoid reserving the last two positions of the far lane for a wide wrist.
    if (n==8 and ref==choice and not a['wide'] and len(runs)==4 and
        all(len(v)==1 for v in runs.values()) and sum(v[0] for v in runs.values())==20):
        full=[m for m in by.values() if runs.get(m['src'])==[m['n']] and not m['lane_used']]
        far=[m for m in full if m['n']==2 and m['wide'] and m['dst']==a['dst']]
        if len(far)==1 and abs(int(far[0]['src'][1:])-int(a['src'][1:]))>=3:
            pair=far[0]
            near=[m for m in full if m['src']==pair['src'] and m['dst']!=a['dst'] and m['travel_mm']+35<=pair['travel_mm']]
            if near:
                # Prioritize a complete alternative 6+4 lane with ordinary wrists.
                ok=[m for m in full if m['dst']==near[0]['dst'] and not m['wide'] and m['free_evidence']>=.95]
                mid=[m for m in ok if m['n']==6 and m['travel_mm']<=a['travel_mm'] and any(j['n']==4 for j in ok)]
                if mid:
                    alt=mid[0]
                    if __import__('os').environ.get('A20_PROBE')=='lane':
                        same=[m for m in full if m['src']==a['src'] and m['dst']==near[0]['dst'] and m['free_evidence']>=.90]
                        if not same:return
                        alt=same[0]
                    return alt['id'],'a20_pair_order',dict(wide_gap_mm=pair['travel_mm']-near[0]['travel_mm'])

    if local and len(runs)>=3 and all(v==[n] for v in runs.values()):
        b=by[ref]
        if (b['n']==n and b['dst']==a['dst'] and not b['wide'] and not b['lane_used']
            and b['free_evidence']>=a['free_evidence'] and b['source_evidence']>=a['source_evidence']
            and b['dest_evidence']>=a['dest_evidence'] and a['travel_mm']-b['travel_mm']>=55):
            return b['id'],'shorter_equal_batch',dict(saved_mm=a['travel_mm']-b['travel_mm'])
    if ref!=choice or 'OS' not in s['observe'] or s['observation_budget_left']<2:return
    missing=t['quota']-sum(map(sum,runs.values()))
    fragments=[k for k,v in runs.items() if len(v)>1]
    if local and missing==2 and len(fragments)==1 and n==8 and any(v==[2] for v in runs.values()):
        # A full visible pair already fits the two remaining slots after this move.
        # Preserve the model's first pick; later observations remain available.
        return
    if 2<=missing<=4 and len(fragments)==1 and 1 in runs[fragments[0]] and fragments[0]!=a['src']:
        return 'OS','isolated_fragment',dict(column=fragments[0],missing=missing)
