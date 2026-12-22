"""Only use sensor state and the deployed controller's kinematics."""
import numpy as np
from servo_preview import preview,EncoderMotion
from inner_pick import pad_clearance

def rollout(loop,state,pose):
    m=loop.motion
    sim=EncoderMotion(m.model,m.config,np.r_[state[:8],m.right])
    sim.last=m.last.copy()
    sim.precision=m.precision
    q=state[:8].copy()
    p,r=pose
    trace=[]
    for stage in ('APPROACH','PRE_CLOSE','DESCEND','LIFT'):
        opening=1. if stage=='APPROACH' else loop.insert
        x=p+[0,0,.082] if stage in ('APPROACH','PRE_CLOSE') else p
        speed={'DESCEND':.0015,'LIFT':.002}.get(stage,.004)
        if stage=='LIFT':
            # Settle the wrist at the pick before the nominal unloaded lift.
            for _ in range(12):q,_=sim.command(q,p,r,opening,speed=.0008)
            x,r=sim.pose(q)
            x=x+[0,0,.14]
        stable=0
        for tick in range(260):
            nxt,ok=sim.command(q,x,r,opening,speed=speed)
            change=np.max(np.abs(q[:7]-nxt[:7]))
            q=nxt
            stable=stable+1 if ok else 0
            if stable>=3 or (not ok and tick>14 and change<1e-7):break
        pe,re=sim.errors(q,x,r)
        trace.append(dict(stage=stage,ticks=tick+1,mm=pe*1000,radians=re,ok=stable>=3))
        if stable<3:return False,trace
    return True,trace

def choose(loop,state,scene):
    ok,trace=rollout(loop,state,loop.pick)
    old=float(loop.pitch[2]) if loop.pitch is not None else 0.
    loop.emit('a7_original',angle=old,trace=trace)
    if ok or trace[-1]['stage'] not in ('DESCEND','LIFT'):return
    for deg in sorted((list(range(-28,29,4))+[a for a in range(-36,37,2) if abs(a)>28]),key=lambda d:(abs(d-old),abs(d))):
        if deg==old:continue
        pose,log=preview(loop.motion,state,loop.goal,deg,loop.insert)
        if pose is None:continue
        clearance=pad_clearance(loop.motion,state,loop.insert,pose,loop.goal,scene.source_box,
                                loop.spec['source_floor_top_offset_m'])
        if min(clearance.values())<.001:continue
        ok,trace=rollout(loop,state,pose)
        loop.emit('a7_candidate',angle=deg,trace=trace,clearance=clearance)
        if not ok:continue
        loop.pick=pose
        loop.pitch=(*pose,deg)
        loop.emit('a7_switch',old=old,new=deg)
        return
    loop.emit('a7_keep_original',angle=old)
