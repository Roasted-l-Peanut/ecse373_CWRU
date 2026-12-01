"""Attractive/repulsive potential fields with dU smoothing and lidar-only avoidance."""
import math
import time
import numpy as np


def wrap(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


class Navigator:
    def __init__(self, sim, robot_handle, target_handle, lidar_handle,
                 robot_scripthandle, lidar_scripthandle, non_obstacles,
                 stop_condition=.015, non_obstacle_radius=.3):
        self.sim=sim
        self.robot_handle=robot_handle
        self.target_handle=target_handle
        self.robot_scripthandle=robot_scripthandle
        self.stop_condition=stop_condition
        self.repulsive_eps=.06
        self.min_thresh=.20
        self.max_thresh=1.2
        self.attractive_eps1=1.
        self.attractive_eps2=3.
        self.attractive_max_thresh=3.
        self.alpha=.2
        self.dU_smooth=np.zeros(2)

    def set_target(self, handle):
        self.target_handle=handle

    def stop(self):
        self.sim.callScriptFunction('stop',self.robot_scripthandle)
        self.dU_smooth=np.zeros(2)

    def attractive_force(self,point,robot_pos):
        delta=robot_pos-point
        distance=np.linalg.norm(delta)
        if distance<self.attractive_max_thresh:
            return self.attractive_eps1*delta
        return self.attractive_eps2*delta/max(distance,1e-6)

    def repulsive_force(self,point,robot_pos):
        delta=point-robot_pos
        distance=np.linalg.norm(delta)
        if self.min_thresh<distance<self.max_thresh:
            return self.repulsive_eps*(1/distance-1/self.max_thresh)*delta/distance**3
        return np.zeros(2)

    def calculate_force(self,robot_pos,target_pos,rangedata_worldframe):
        dU=-self.attractive_force(target_pos,robot_pos)
        if not rangedata_worldframe.size:
            return dU
        offsets=rangedata_worldframe[:,:2]-robot_pos
        ranges=np.linalg.norm(offsets,axis=1)
        goal_distance=np.linalg.norm(target_pos-robot_pos)
        # Repel obstacles along the remaining route, including the final body
        # footprint. Fixtures beyond the destination are not on that route.
        mask=(ranges>self.min_thresh)&(ranges<min(self.max_thresh,goal_distance+.44))
        indices=np.flatnonzero(mask)
        if len(indices):
            angles=np.arctan2(offsets[indices,1],offsets[indices,0])
            sectors=np.minimum(15,((angles+math.pi)*16/(2*math.pi)).astype(int))
            for sector in range(16):
                members=indices[sectors==sector]
                if len(members):
                    i=members[np.argmin(ranges[members])]
                    dU-=self.repulsive_force(rangedata_worldframe[i,:2],robot_pos)
        return dU

    def nav_to(self,align=True,timeout=180):
        self.dU_smooth=np.zeros(2)
        start=None;settled=None;last_report=-10;last_update=None
        try:
            while True:
                try:
                    data=self.sim.callScriptFunction('snapshot',self.robot_scripthandle,self.target_handle)
                except Exception:
                    if self.sim.getSimulationState()==self.sim.simulation_stopped:
                        raise RuntimeError('Simulation stopped during navigation') from None
                    raise
                now=data['time']
                if start is None:start=now
                if data.get('drive_error'):raise RuntimeError(data['drive_error'])
                if data['tilt']>.20:raise RuntimeError('Base tilted more than 0.20 rad; navigation stopped')
                if now-start>timeout:raise RuntimeError('Navigation timed out')
                position=np.array(data['pose'][:2])+.0623*np.array([math.cos(data['yaw']),math.sin(data['yaw'])])
                target=np.array(data['target'][:2])
                if align:target+=.0623*np.array([math.cos(data['target_yaw']),math.sin(data['target_yaw'])])
                distance=float(np.linalg.norm(target-position))
                yaw_error=wrap(data['target_yaw']-data['yaw'])
                points=np.asarray(data['points'] or [],dtype=float).reshape(-1,3)
                dU=self.calculate_force(position,target,points)
                elapsed=.05 if last_update is None else max(.01,now-last_update)
                alpha=1-(1-self.alpha)**min(4.,elapsed/.05)
                self.dU_smooth=(1-alpha)*self.dU_smooth+alpha*dU
                last_update=now
                v=w=0.
                if distance<=self.stop_condition:
                    if align and abs(yaw_error)>.045:
                        w=float(np.clip(1.8*yaw_error,-.5,.5))
                    elif data['linear_speed']<.015 and abs(data['angular_speed'])<.03:
                        if settled is None:settled=now
                        if now-settled>=.35:return
                    else:settled=None
                else:
                    settled=None
                    heading=math.atan2(self.dU_smooth[1],self.dU_smooth[0])
                    error=wrap(heading-data['yaw'])
                    w=float(np.clip(2*error,-.65,.65))
                    v=min(.25,.7*distance)*max(0.,math.cos(error))**3
                    if abs(error)>.7:v=0.
                    if align and distance<.25:
                        alpha=error;sign=1.
                        if abs(alpha)>math.pi/2:alpha=wrap(alpha+math.pi);sign=-1.
                        beta=wrap(yaw_error-alpha)
                        v=sign*min(.12,.65*distance)*max(0.,math.cos(alpha))
                        w=float(np.clip(2*alpha-.65*beta,-.5,.5))
                self.sim.callScriptFunction('setVelocity',self.robot_scripthandle,v,w)
                if now-last_report>5:
                    print(f'{self.sim.getObjectAlias(self.robot_handle)}: distance {distance:.2f} m, '
                          f'lidar stop: {data.get("safety_reason", "")}',flush=True)
                    last_report=now
                time.sleep(.06)
        finally:
            try:self.stop()
            except Exception:pass
