import math
def allow(s, choice, alignment):
    # Use only observed state. Preserve default camera for sparse remnants,
    # skewed trays, retries, and cases with executable transfers.
    if (choice!='OS' or s['transfers'] or not s['source_unresolved']
        or s['observation_budget_left']!=2 or len(s['trays'])!=1
        or not math.isfinite(alignment) or abs(alignment)<math.cos(math.radians(20))):
        return False
    tray=next(iter(s['trays'].values()))
    remaining=tray['quota']-tray['verified']
    if remaining<2 or sum(tray['seen_columns'])!=tray['verified']:return False
    length=max(tray['capacity'])
    return sum(len(row)==1 and row[0]>=length for row in s['seen_source_runs'].values())>=2
