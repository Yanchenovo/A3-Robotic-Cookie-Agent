def propose(s,choice):
    if len(s['trays'])!=1 or s['turn']<=1:return
    tray=s['trays'].get('T1',{})
    if tray.get('capacity')!=[10,10] or tray.get('quota')!=20:return
    runs=s['seen_source_runs'];moves=s['transfers']
    a=next((m for m in moves if m['id']==choice),None)
    if not a:return
    same=[m for m in moves if m['dst']==a['dst'] and m['free_evidence']>=.90]
    if a['n']==6 and not a['lane_used'] and tray['verified']==10 and not a['wide']:
        for m in same:
            if m['n']!=4 or runs.get(m['src'])!=[4]:continue
            if (m['wide'] and abs(int(a['src'][1:])-int(m['src'][1:]))>=2 and sorted(runs.values())==[[4],[6]] and m['free_evidence']>=.99 and
                m['travel_mm']-a['travel_mm']<=65):
                return m['id'],'wide_before_packing'
    if a['n']==2 and a['lane_used']==8 and runs.get(a['src'])!=[2] and tray['verified']==8:
        intact=[m for m in same if m['n']==2 and runs.get(m['src'])==[2] and not m['wide']]
        if not intact and a['travel_mm']>=600 and sorted(runs.values())==[[2],[4],[6]] and 'OS' in s['observe'] and s['observation_budget_left']==2:
            return 'OS','inspect_pair'


def closer_lane(s,choice):
    from batch_decider import rule
    if s['turn']>2 or len(s['trays'])!=1:return
    t=s['trays'].get('T1',{})
    if t.get('capacity')!=[10,10] or t['verified'] or any(t['seen_columns']) or t['quota']!=20:return
    runs=s['seen_source_runs']
    if len(runs)!=4 or any(len(r)!=1 for r in runs.values()) or sum(r[0] for r in runs.values())!=20:return
    by={m['id']:m for m in s['transfers']}
    a=by.get(choice);b=by.get(rule(s))
    if not a or not b or a['n']!=8 or runs.get(a['src'])!=[8]:return
    if any(a[k]!=b[k] for k in ('src','n','wide')) or a['dst']==b['dst']:return
    if any(b[k]<a[k] for k in ('free_evidence','source_evidence','dest_evidence')):return
    gap=a['travel_mm']-b['travel_mm']
    if gap >= (35 if a['wide'] else 25):return b['id'],gap
