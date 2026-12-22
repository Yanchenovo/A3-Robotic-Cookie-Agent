from dataclasses import replace
import numpy as np
from observed_source import segments, refine_columns, MEASURED

def adjust(packet,scene,spec,spans):
    candidate,_=refine_columns(packet,scene,spec,spans)
    pairs=list(zip(scene.source_cookies,candidate.source_cookies,strict=True))
    delta=[np.linalg.norm(x.position-y.position) for x,y in pairs]
    if any(not np.isfinite(d) or d>.008 for d in delta):
        return scene,0
    cols={y.column for (x,y),d in zip(pairs,delta) if y.position_model==MEASURED and d>=.0005}
    if not cols:return scene,0
    return replace(scene,source_cookies=tuple(y if y.column in cols else x for x,y in pairs)),len(cols)

def aim(loop,packet,center,attempt):
    if not getattr(loop,'a12_focus',False):return center
    loop.a12_focus=False
    from source_reobserve import focus
    scene=loop.scene
    fits,_=segments(packet.rgbd,scene.source_box,loop.spec)
    b=scene.source_box
    hints={int(o.column):float((o.position-b.position) @ b.rotation[:,0]) for o in scene.source_cookies if o.column is not None}
    tol=.6*loop.spec['cookie_half_size'][0]
    unknown={str(k) for k,x in hints.items() if sum(abs(x-f['x_m'])<tol for f in fits)!=1}
    dense=[dict(needs_view=True,reason='missing_count',focus_xy_m=[f['x_m'],0.]) for f in fits if all(abs(f['x_m']-x)>=tol for x in hints.values())]
    result=focus(packet,scene,loop.spec,unknown,dense,attempt)
    if result:
        pt,info=result
        if info['reason']=='entry_floor' and np.isfinite(pt).all() and np.linalg.norm(pt-center)>.001:
            loop.emit('a12_view',reason=info['reason'],xy=pt.tolist())
            return pt
    return center

def install(live):
    parent=live.ImageLoop
    class Experiment(parent):
        def choose_pick(self,packet,scene):
            if scene is not None and self.phase=='LOCATE':
                spans=segments(packet.rgbd,scene.source_box,self.spec)
                updated,n=adjust(packet,scene,self.spec,spans)
                if n:
                    self.emit('a12_column',changes=int(n),refresh=self.pending is not None)
                    self.trays_seen={k:replace(v,source_cookies=updated.source_cookies) for k,v in self.trays_seen.items()}
                    self.scene=scene=updated
            return super().choose_pick(packet,scene)
    live.ImageLoop=Experiment
