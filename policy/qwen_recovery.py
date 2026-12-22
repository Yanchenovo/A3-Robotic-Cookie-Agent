"""Certified post-release clearance and wider wrist pitches for a single target as well."""
import numpy as np
from a3_batch_skills.rgbd_localization import LocalizationFailure
from a3_continuability.sensor_batch_loop import EncoderMotion
from inner_pick import pad_clearance
from servo_preview import preview


def retreat_waypoint(motion,state,requested,orientation,opening,rim_z,*,extra=False):
    for drop in ((.065,.070,.075,.080,.085,.090) if extra else (0.,.02,.04,.06)):
        point=np.asarray(requested)-[0.,0.,drop]
        # Pad-center height less a conservative bound on pad extent.
        if point[2]+(orientation@motion.pad_offset)[2]-.025 < rim_z+.020:
            continue
        shadow=EncoderMotion(motion.model,motion.config,np.r_[state[:8],motion.right])
        shadow.last=motion.last.copy()
        shadow.precision=motion.precision
        shadow.reference_q=None if motion.reference_q is None else motion.reference_q.copy()
        q=np.array(state[:8],copy=True)
        for _ in range(260):
            nxt,reached=shadow.command(q,point,orientation,opening,speed=.004)
            if reached:return point,drop
            if np.max(np.abs(nxt[:7]-q[:7]))<1e-7:break
            q=nxt
    return None,None


def wider_grasp(loop,goal,state):
    if loop.scene is None:return False
    width=np.ptp(goal.source_positions@goal.source_rotation[:,1])+2*goal.half_size[1]
    opening=float(np.clip((width-.0038)/.085,0,1))
    angles=(-16,16,-20,20,-24,24,-28,28)
    # Only expand the search on the last available observation. All extra
    # candidates go through the same reach, descent and pad clearance gates.
    if getattr(loop,"decision_views",0)>=2:
        angles+=(-22,22,-26,26,-30,30,-32,32,-34,34,-36,36)
    if getattr(loop,"a19_last_view",False) and loop.decision_views>=2 and len(goal.source_positions)<=4:
        angles+=tuple(a for n in range(15,37) for a in (-n,n) if a not in angles)
    if ((getattr(loop,'a24_pitch_trial',False) or getattr(loop,'a24_pitch_ok',False)) and len(goal.source_positions)<=2
            and (getattr(loop,'decision_views',0)>=2 or getattr(loop,'a24_pitch_ok',False))):
        angles+=tuple(a for n in range(37,49) for a in (-n,n))
    for degrees in angles:
        pose,trace=preview(loop.motion,state,goal,degrees,opening)
        if pose is None:
            if len(angles)>8:
                loop.emit("grasp_preview_rejected",degrees=degrees,count=len(goal.source_positions),trace=trace[-1])
            continue
        clear=pad_clearance(loop.motion,state,opening,pose,goal,loop.scene.source_box,
                            loop.spec["source_floor_top_offset_m"])
        if min(clear.values())<.001:
            if len(angles)>8:
                loop.emit("pad_clearance_rejected",degrees=degrees,count=len(goal.source_positions),clearance=clear)
            continue
        if abs(degrees)>36:
            loop.emit('a24_pitch',degrees=degrees,count=len(goal.source_positions),clearance=clear)
        loop.pitch=(*pose,degrees)
        loop.emit("single_tray_grasp_preview",degrees=degrees,source_column=goal.source_column,
                  clearance_m=clear,pad_error_mm=trace[-1]["pad_error_mm"])
        return True
    return False


def install(module):
    parent=module.ImageLoop
    class Recovery(parent):
        def get_goal(self,packet,scene,index,column):
            try:
                return super().get_goal(packet,scene,index,column)
            except LocalizationFailure as exc:
                if "five-cookie" not in str(exc).lower():raise
                original=exc
            # The old five-piece route checks the floor from the front wall even when
            # the exposed run is at the back. Recheck the other end in the actual RGB-D.
            from batch_candidates import sources
            from a3_batch_skills.visual_goals import VisualBatchGoal,floor_visibility,rectangle_samples
            from visual_targets import regions
            candidates=sources(packet,scene,self.spec,5)
            if column not in candidates:raise original
            xyz,entry=candidates[column]
            dest=regions(self.spec)[index];half=np.asarray(self.spec["cookie_half_size"])
            box=scene.target_box
            seen=np.asarray([c.position for c in scene.target_cookies]).reshape(-1,3)
            local=(seen-box.position)@box.rotation
            lo=dest[:,:2].min(0)-half[:2]+.001;hi=dest[:,:2].max(0)+half[:2]-.001
            if np.any(np.all((local[:,:2]>=lo)&(local[:,:2]<=hi),axis=1)):raise original
            empty=floor_visibility(packet.rgbd,box,rectangle_samples(lo,hi),self.spec["floor_offset_m"])
            if empty<.9:raise original
            self.emit("measured_exposed_run",source_column=int(column),entry_fraction=entry)
            return VisualBatchGoal(index,xyz,scene.source_box.rotation,dest,box.position,box.rotation,half,
                                   packet.timestamp,column,entry,empty)

        def act(self,packet,*,fresh=True):
            self.retreat_state=packet.observation["observation.state"]
            if self.phase=='RETREAT' and getattr(self,'a13_stalled',False) and self.age>=145:
                rim=max(self.scene.source_box.rim_z,self.scene.target_box.rim_z)
                gap=float(packet.pad_midpoint_world[2]-rim)
                if self.age in (145,205):self.emit('a13_retreat_check',pad_gap=gap)
                # After a failed preview use a measured clear waypoint only.
                # Normal servo convergence and the full observation clearance check still apply.
                if gap>=.070 and self.encoder_settling.count>=6:
                    pos,rot=self.motion.pose(self.retreat_state)
                    self.motion.resync(self.retreat_state,self.opening)
                    self.move_goal=(pos.copy(),rot.copy())
                    self.stable=0
                    self.a13_stalled=False
                    self.emit('a13_clear_waypoint',pad_gap=gap)
            return super().act(packet,fresh=fresh)

        def transition(self,phase,goal=None):
            if phase=="TRANSPORT" and getattr(self,"transit_height",None) is not None:
                goal=(self.place[0]+[0,0,self.transit_height],self.place[1])
                self.transit_height=None
            if phase=="RETREAT" and self.phase=="OPEN" and self.scene is not None:
                p,drop=retreat_waypoint(self.motion,self.retreat_state,*goal,self.opening,self.scene.target_box.rim_z)
                from a14_view import rotated
                self.a13_stalled=False
                if p is None and rotated(self.scene):
                    rim=max(self.scene.source_box.rim_z,self.scene.target_box.rim_z)
                    p,drop=retreat_waypoint(self.motion,self.retreat_state,*goal,self.opening,rim,extra=True)
                    self.a13_stalled=p is None
                    self.emit('a13_retreat_search',drop_m=drop)
                if p is not None:
                    goal=(p,goal[1])
                    self.emit("retreat_preview",reduction_mm=1000*drop)
            return super().transition(phase,goal)

        def reachable_pick(self,goal,state):
            if super().reachable_pick(goal,state):return True
            return getattr(self,"single_wide",False) and wider_grasp(self,goal,state)

        def choose_pick(self,packet,scene):
            self.single_wide=self.pending is not None and len(self.finished_bins)<2
            try:
                return super().choose_pick(packet,scene)
            except LocalizationFailure as exc:
                if self.single_wide or len(self.finished_bins)>=2 or "Observed group outside grasp IK tolerance" not in str(exc):
                    raise
                self.single_wide=True
                return super().choose_pick(packet,scene)
            finally:self.single_wide=False
    module.ImageLoop=Recovery
