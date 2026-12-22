"""Preempt a suspected hidden neighbour. Never use the depth cue to invent a grasp."""
import numpy as np
from a3_batch_skills.rgbd import unproject

def cue(loop,packet,scene,state,choice,goals):
    if choice not in goals or len(state['trays'])!=1 or 'OS' not in state['observe']:return
    tray=next(iter(state['trays'].values()))
    if tray['verified'] or state['turn']!=1 or min(tray['capacity'])<5:return
    goal=goals[choice][1]
    n=len(goal.source_positions)
    if len(scene.source_cookies)+1!=tray['quota'] or n<3:return
    source=scene.source_box;h=goal.half_size
    pts=(goal.source_positions-source.position)@source.rotation
    x=np.median(pts[:,0]);lo,hi=pts[:,1].min(),pts[:,1].max()
    top=loop.spec['source_floor_top_offset_m']+2*h[2]
    votes=[]
    for frame in packet.rgbd.frames:
        local=(unproject(frame)-source.position)@source.rotation
        on=(np.ptp(frame.rgb,axis=2)>40)&(frame.rgb.max(2)>45)
        on&=np.isfinite(local).all(2)&(np.abs(local[:,:,:2])<source.inner_half_size-.001).all(2)
        on&=(abs(local[:,:,0]-x)<h[0]-.001)&(abs(local[:,:,2]-top)<.005)
        y=local[on,1]
        votes.extend(y[(y<lo-h[1]-.0008)|(y>hi+h[1]+.0008)])
    if len(votes)>=18:
        y=float(np.median(votes));why='extra_top'
    else:
        y=float((lo+hi)/2);why='short_inventory'
    center=source.position[:2]+source.rotation[:2,:2]@np.array([x,y])
    loop.emit('a15_prelook',why=why,pixels=len(votes),column=int(goal.source_column),count=n)
    return center

def low(loop,packet,scene):
    b=scene.source_box;floor=loop.spec['source_floor_top_offset_m']
    bins=[]
    for f in packet.rgbd.frames:
        p=(unproject(f)-b.position)@b.rotation
        valid=(np.abs(p[:,:,:2])<b.inner_half_size-.004).all(2)&(np.ptp(f.rgb,axis=2)>40)
        valid&=(p[:,:,2]-floor>.003)&(p[:,:,2]-floor<.010)
        if valid.sum()>100:bins.append(np.median(p[valid,:2],axis=0))
    if len(bins)<2:return
    for i,a in enumerate(bins):
        for c in bins[i+1:]:
            if np.linalg.norm(a-c)<.016:
                loop.emit('a15_low_surface',local_xy=((a+c)/2).tolist())
                return b.position[:2]+b.rotation[:2,:2]@((a+c)/2)
