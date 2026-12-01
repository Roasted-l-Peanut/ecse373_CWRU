sim=require('sim')
local ORDER={'bottle','cup','apple'}
local HEIGHTS={bottle=.239,cup=.151,apple=.105}
local SPACING=0.40 -- metres of actual belt travel between items

local function spawn(position)
    local kind=ORDER[nextKind]
    local h=sim.copyPasteObjects({templates[kind]},3)[1]
    sim.setObjectAlias(h,'ConveyorItem')
    local p=sim.getObjectPosition(source,sim.handle_world);p[3]=p[3]+HEIGHTS[kind]/2
    sim.setObjectPose(h,sim.handle_world,{p[1],p[2],p[3],0,0,0,1})
    sim.setObjectInt32Param(h,sim.shapeintparam_static,0)
    for _,part in ipairs(sim.getObjectsInTree(h,sim.handle_all,0)) do
        sim.setObjectInt32Param(part,sim.objintparam_visibility_layer,part==h and 0 or 1)
    end
    sim.resetDynamicObject(h)
    active[#active+1]={h=h,born=sim.getSimulationTime()}
    history[#history+1]={class_name=kind,time_sim_s=sim.getSimulationTime(),belt_position_m=position}
    if #history>60 then table.remove(history,1) end
    for _,script in ipairs(grabbers) do sim.callScriptFunction('refreshGraspableItems',script) end
    nextKind=nextKind%#ORDER+1;lastSpawnPosition=position
end

function status()
    return {spawn_history=history,spacing_m=SPACING,active_count=#active,
        belt_speed_mps=sim.readCustomTableData(belt,'__state__').vel or 0}
end

function sysCall_init()
    belt=sim.getObject('/conveyor');source=sim.getObject('/ConveyorFeeder/GarbageSpawn')
    templates={bottle=sim.getObject('/BottlePhysicsTemplate'),cup=sim.getObject('/CupPhysicsTemplate'),apple=sim.getObject('/ApplePhysicsTemplate')}
    grabbers={};active={};history={};nextKind=1;lastSpawnPosition=nil
    for _,h in ipairs(sim.getObjectsInTree(sim.handle_scene,sim.sceneobject_script,0)) do
        if sim.getObjectAlias(h)=='GraspControl' then grabbers[#grabbers+1]=h end
    end
end

function sysCall_actuation()
    local now=sim.getSimulationTime()
    local position=sim.readCustomTableData(belt,'__state__').pos or 0
    if now>=1 and (not lastSpawnPosition or math.abs(position-lastSpawnPosition)>=SPACING) then spawn(position) end
    for i=#active,1,-1 do
        local item=active[i]
        if not sim.isHandle(item.h) then table.remove(active,i)
        else
            local owner=sim.readCustomStringData(item.h,'graspOwner') or ''
            if owner~='' then item.wasHeld=true end
            -- Delivered items belong to navigation/bin inventory for the rest of the run.
            if owner=='' and not item.wasHeld and now-item.born>42 then
                sim.removeModel(item.h);table.remove(active,i)
            end
        end
    end
end

function sysCall_cleanup()
    for _,item in ipairs(active or {}) do if sim.isHandle(item.h) then sim.removeModel(item.h) end end
end
