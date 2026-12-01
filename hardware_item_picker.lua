sim=require('sim')
simIK=require('simIK')
local HEIGHTS={bottle=.239,cup=.151,apple=.105}
local SPEED=.35

local function velocity()
    local speed=sim.readCustomTableData(belt,'__state__').vel or 0
    local m=sim.getObjectMatrix(belt,sim.handle_world)
    return {m[1]*speed,m[5]*speed,m[9]*speed}
end

local function distance(a,b)
    return math.sqrt((a[1]-b[1])^2+(a[2]-b[2])^2+(a[3]-b[3])^2)
end

local function predict(p,stamp,now)
    local v=velocity()
    return {p[1]+v[1]*(now-stamp),p[2]+v[2]*(now-stamp),p[3]}
end

function captureFrame()
    sim.handleVisionSensor(camera)
    local image,res=sim.getVisionSensorImg(camera)
    local depth=sim.getVisionSensorDepth(camera,1)
    return image,depth,res,sim.getObjectMatrix(camera,sim.handle_world),
        sim.getObjectFloatParam(camera,sim.visionfloatparam_perspective_angle),sim.getSimulationTime(),
        {belt_matrix=sim.getObjectMatrix(belt,sim.handle_world),top_z=settings.top_z,
         center_y=0,half_width=.20,item_heights_m=HEIGHTS}
end

function submitDetections(items,stamp)
    local now=sim.getSimulationTime()
    if type(items)~='table' or type(stamp)~='number' or stamp~=stamp or stamp>now or now-stamp>.8 then return false end
    if state~='waiting' and state~='approach' and state~='descend' then return false end
    local inverse=sim.getObjectMatrix(belt,sim.handle_world);sim.invertMatrix(inverse)
    local best,bestX=nil,-math.huge
    for _,p in ipairs(items) do
        if type(p)=='table' and settings.allowed_classes[p[4]] then
            local valid=true
            for i=1,3 do if type(p[i])~='number' or p[i]~=p[i] or math.abs(p[i])>100 then valid=false end end
            if valid then
                local q=sim.multiplyVector(inverse,{p[1],p[2],p[3]})
                local expected=measurement and predict(measurement,measuredAt,stamp)
                if q[1]>-.20 and q[1]<.20 and math.abs(q[2])<.12 and math.abs(q[3]-settings.top_z-HEIGHTS[p[4]])<.025 then
                    if state=='waiting' then
                        if q[1]>bestX then best=p;bestX=q[1] end
                    elseif p[4]==selectedClass and distance(p,expected)<.06 then
                        measurement={p[1],p[2],p[3]};measuredAt=stamp;return false
                    end
                end
            end
        end
    end
    if best then
        if pending and pending[4]==best[4] and stamp>pendingAt and stamp-pendingAt<1
            and distance(best,predict(pending,pendingAt,stamp))<.05 then
            selectedClass=best[4];measurement={best[1],best[2],best[3]};measuredAt=stamp
            pending=nil;state='approach';stateAt=now;return true
        end
        pending={best[1],best[2],best[3],best[4]};pendingAt=stamp
    end
    return false
end

local function move(goal,dt)
    local p=sim.getObjectPosition(target,sim.handle_world)
    local fraction=math.min(1,SPEED*dt/math.max(distance(p,goal),1e-9))
    for i=1,3 do p[i]=p[i]+fraction*(goal[i]-p[i]) end
    sim.setObjectPosition(target,sim.handle_world,p)
    simIK.setObjectMatrix(env,mapping[arm],simIK.handle_world,sim.getObjectMatrix(arm,sim.handle_world))
    simIK.setObjectMatrix(env,mapping[target],simIK.handle_world,sim.getObjectMatrix(target,sim.handle_world))
    local result=simIK.handleGroup(env,group,{syncWorlds=false,allowError=false})
    if result==simIK.result_success then simIK.syncToSim(env,{group}) else ikFailures=ikFailures+1 end
    return distance(sim.getObjectPosition(tip,sim.handle_world),goal)
end

local function change(nextState)
    state=nextState;stateAt=sim.getSimulationTime()
end

local function fault(message)
    failure=message;state='fault'
    if (sim.getInt32Signal(heldSignal) or -1)==-1 then sim.setInt32Signal(gripSignal,0) end
    sim.addLog(sim.verbosity_errors,settings.robot_name..': '..message)
end

function status()
    local held=sim.getInt32Signal(heldSignal) or -1
    return {robot=settings.robot_name,state=state,picked=picked,by_class=byClass,
        held=held,selectedClass=selectedClass or '',failure=failure,
        ready_for_navigation=state=='carrying' and held~=-1,
        arm_control_released=state=='carrying' or state=='awaiting_return' or state=='paused',
        ikFailures=ikFailures,sortErrors=sortErrors,
        target=sim.getObjectPosition(target,sim.handle_world),
        tip=sim.getObjectPosition(tip,sim.handle_world),tip_down=-sim.getObjectMatrix(tip,sim.handle_world)[11]}
end

function pausePickup()
    if state~='ready' and state~='waiting' and state~='carrying' and state~='awaiting_return' and state~='paused' and state~='fault' then
        return false,'A pickup is still in progress'
    end
    change('paused')
    return true,'Pickup paused; arm control released'
end

function resumePickup()
    if (sim.getInt32Signal(heldSignal) or -1)~=-1 then return false,'Release the held item first' end
    if state~='waiting' and state~='carrying' and state~='awaiting_return' and state~='paused' and state~='fault' then
        return false,'A pickup is still in progress'
    end
    local park=sim.getObject(settings.pickup_marker)
    local p=sim.getObjectPosition(robot,sim.handle_world)
    local q=sim.getObjectPosition(park,sim.handle_world)
    local yaw=sim.getObjectOrientation(robot,sim.handle_world)[3]-sim.getObjectOrientation(park,sim.handle_world)[3]
    if math.sqrt((p[1]-q[1])^2+(p[2]-q[2])^2)>.06 or math.abs(math.atan(math.sin(yaw),math.cos(yaw)))>.12 then
        return false,'Return to the pickup marker and heading before resuming'
    end
    settings.ready_position=sim.multiplyVector(sim.getObjectMatrix(robot,sim.handle_world),settings.ready_local)
    measurement=nil;selectedClass=nil;pending=nil;failure=''
    sim.setInt32Signal(gripSignal,0);change('ready')
    return true,'Pickup resumed'
end

function sysCall_init()
    settings=sim.readCustomTableData(sim.getObject('.'),'picker_setup')
    belt=sim.getObject('/conveyor');camera=sim.getObject('/'..settings.robot_name..'/RobotCamera')
    arm=sim.getObject('/'..settings.robot_name..'/forceSensor/Sawyer')
    robot=sim.getObject('/'..settings.robot_name)
    tip=sim.getObject(settings.tip_path);target=sim.getObject(settings.target_path)
    settings.ready_position=sim.multiplyVector(sim.getObjectMatrix(robot,sim.handle_world),settings.ready_local)
    sim.setObjectPose(target,sim.handle_world,{settings.ready_position[1],settings.ready_position[2],settings.ready_position[3],1,0,0,0})
    gripSignal=settings.robot_name..'_grip';heldSignal=settings.robot_name..'_heldObject'
    sim.setInt32Signal(gripSignal,0)
    for _,name in ipairs({'leftMotor','rightMotor'}) do
        sim.setJointTargetVelocity(sim.getObject('/'..settings.robot_name..'/'..name),0)
    end
    joints={}
    for _,h in ipairs(sim.getObjectsInTree(arm,sim.sceneobject_joint,0)) do
        if sim.getObjectAlias(h)=='joint' then joints[#joints+1]=h end
    end
    env=simIK.createEnvironment();group=simIK.createGroup(env)
    simIK.setGroupCalculation(env,group,simIK.method_damped_least_squares,.05,100)
    local element
    element,mapping=simIK.addElementFromScene(env,group,arm,tip,target,simIK.constraint_position+simIK.constraint_alpha_beta)
    state='ready';stateAt=sim.getSimulationTime();picked=0;ikFailures=0;sortErrors=0
    byClass={bottle=0,cup=0,apple=0};failure='';measurement=nil;pending=nil
end

function sysCall_actuation()
    local now,dt=sim.getSimulationTime(),sim.getSimulationTimeStep()
    if state=='ready' then
        for i,h in ipairs(joints) do sim.setJointTargetPosition(h,settings.ready_joints[i]) end
        if distance(sim.getObjectPosition(tip,sim.handle_world),settings.ready_position)<.035
            and -sim.getObjectMatrix(tip,sim.handle_world)[11]>.99 then
            for i,h in ipairs(joints) do simIK.setJointPosition(env,mapping[h],settings.ready_joints[i]) end
            sim.setObjectPose(target,sim.handle_world,{settings.ready_position[1],settings.ready_position[2],settings.ready_position[3],1,0,0,0})
            change('waiting')
        elseif now-stateAt>12 then fault('Ready pose timed out') end
    elseif state=='approach' or state=='descend' or state=='grip' then
        local p=predict(measurement,measuredAt,now)
        local goal={p[1],p[2],p[3]+(state=='approach' and .16 or .030)}
        local error=move(goal,dt)
        if state=='approach' and error<.045 then change('descend')
        elseif state=='descend' and error<.025 and -sim.getObjectMatrix(tip,sim.handle_world)[11]>.99 then
            sim.setInt32Signal(gripSignal,1);change('grip')
        elseif state=='grip' then
            local held=sim.getInt32Signal(heldSignal) or -1
            if held~=-1 then
                local actual=sim.readCustomTableData(held,'item').class
                if actual~=selectedClass then sortErrors=sortErrors+1;fault('Unexpected grabbed class: '..tostring(actual));return end
                picked=picked+1;byClass[selectedClass]=byClass[selectedClass]+1
                local actualTip=sim.getObjectPosition(tip,sim.handle_world)
                lift={actualTip[1]+settings.side*.12,actualTip[2],actualTip[3]+.16}
                change('lift')
            elseif now-stateAt>2 then fault('Plate did not confirm attachment') end
        end
        if now-stateAt>10 then fault('Pickup approach timed out') end
    elseif state=='lift' then
        if move(lift,dt)<.025 then change('carrying')
        elseif now-stateAt>12 then fault('Lift timed out') end
    elseif state=='carrying' then
        -- Keep joint targets unchanged so the tool can travel with the mobile base.
        if (sim.getInt32Signal(heldSignal) or -1)==-1 then change('awaiting_return') end
    end
end

function sysCall_cleanup()
    if env then simIK.eraseEnvironment(env) end
    if gripSignal then sim.setInt32Signal(gripSignal,0) end
end
