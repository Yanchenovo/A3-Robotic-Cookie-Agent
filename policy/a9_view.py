ARMS='A'

def view_mode(state,choice):
    if choice!='OS' or state['transfers'] or not state['source_unresolved'] or len(state['trays'])!=1:return
    tray=next(iter(state['trays'].values()))
    if tray['verified']<=0 or sum(tray['seen_columns'])!=tray['verified']:return
    deficit=tray['quota']-tray['verified']
    runs=state['seen_source_runs']
    if 'A' in ARMS and state['observation_budget_left']==2 and len(runs)==1:
        pieces=next(iter(runs.values()))
        if len(pieces)>1 and sum(pieces)<deficit and max(pieces)<deficit:return 'overview'
    if 'B' in ARMS and not runs and deficit==1 and state['observation_budget_left']==1:
        return 'history'
