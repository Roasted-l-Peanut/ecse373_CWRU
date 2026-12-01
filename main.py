"""Pick, fold, deliver, and return. Use --headless --cycles 1 for one cycle."""
import argparse
import multiprocessing as mp
import time

from coppeliasim_zmqremoteapi_client import RemoteAPIClient
from navigate import Navigator


def wait_picker(sim, picker, predicate, timeout=90):
    start = sim.getSimulationTime()
    previous = None
    while sim.getSimulationState() != sim.simulation_stopped:
        status = sim.callScriptFunction('status', picker)
        if status['state'] != previous:
            print(f"{status['robot']}: {status['state']}", flush=True)
            previous = status['state']
        if status['state'] == 'fault':
            raise RuntimeError(f"{status['robot']}: {status['failure']}")
        if predicate(status):
            return status
        if sim.getSimulationTime()-start > timeout:
            raise RuntimeError(f"{status['robot']}: wait timed out in {status['state']}")
        time.sleep(.1)
    raise RuntimeError('Simulation stopped')


def checked_call(sim, picker, function):
    result = sim.callScriptFunction(function, picker)
    if isinstance(result, (tuple, list)):
        ok, reason = result
    else:
        ok, reason = result, function+' rejected'
    if not ok:
        raise RuntimeError(reason)


def general_bot(bot, cycles=0):
    client = RemoteAPIClient()
    sim = client.require('sim')
    drive = None
    phase='startup'
    try:
        while (sim.getSimulationState() == sim.simulation_stopped
               or sim.getSimulationTime() == 0):
            time.sleep(.1)
        name = bot+'Bot'
        robot = sim.getObject('/'+name)
        picker = sim.getObject('/'+name+'Picker')
        drive = sim.getObject('/'+name+'/script1')
        pickup = sim.getObject('/'+bot+'PickupPark')
        park = sim.getObject('/'+bot+'Park')
        lidar = sim.getObject('/'+name+'Lidar')
        nav = Navigator(sim, robot, pickup, None, drive, lidar, [])
        checked_call(sim, picker, 'startTravel')
        wait_picker(sim, picker, lambda s: s['ready_for_navigation'])
        completed = 0
        route = [sim.getObject('/'+bot+'AisleEntry'),
                 sim.getObject('/'+bot+'AisleExit')]
        while not cycles or completed < cycles:
            phase='dock_at_pickup'
            nav.set_target(pickup)
            nav.nav_to()
            checked_call(sim, picker, 'resumePickup')
            phase='pick_and_fold'
            wait_picker(sim, picker, lambda s: s['state'] == 'carrying'
                        and s['ready_for_navigation'])
            for waypoint in route:
                phase='travel_to_bin_via_aisle'
                nav.set_target(waypoint)
                nav.nav_to(align=False)
            nav.set_target(park)
            phase='dock_at_bin'
            nav.nav_to()
            checked_call(sim, picker, 'beginDropoff')
            phase='release_and_fold'
            wait_picker(sim, picker, lambda s: s['state'] == 'traveling'
                        and s['ready_for_navigation'], timeout=65)
            completed += 1
            print(f'{name}: delivered {completed} item(s); returning to pickup', flush=True)
            for waypoint in reversed(route):
                phase='return_via_aisle'
                nav.set_target(waypoint)
                nav.nav_to(align=False)
            nav.set_target(pickup)
            phase='return_to_pickup'
            nav.nav_to()
        print(f'{name}: cycle complete; parked folded at pickup', flush=True)
    except Exception as error:
        import json
        from pathlib import Path
        failure={'robot':bot+'Bot','phase':phase,'error':str(error)}
        if drive is not None:
            try:
                failure['drive_history']=sim.callScriptFunction('getHistory',drive)
            except Exception:
                pass
        destination=Path(__file__).with_name('last_'+bot+'_failure.json')
        destination.write_text(json.dumps(failure,indent=2))
        print(f'{bot} stopped in {phase}: {error}. Details: {destination.name}',flush=True)
        raise
    finally:
        if drive is not None:
            try:
                sim.callScriptFunction('stop', drive)
            except Exception:
                pass
        client.socket.close(linger=0)
        client.context.term()


def run_camera(headless, stop_event):
    from vision import Vision
    with Vision(headless=headless) as vision:
        while not stop_event.is_set():
            if vision.sim.getSimulationState() == vision.sim.simulation_stopped:
                time.sleep(.1)
                continue
            active=False
            for controller in vision.controllers:
                status = vision.sim.callScriptFunction('status', controller)
                if status['state'] in ('waiting', 'approach', 'descend'):
                    active=True
                    vision.process_controller(controller)
            if not headless:
                import cv2
                if cv2.waitKey(1) & 0xff in (ord('q'), 27):
                    stop_event.set()
            time.sleep(.03 if active else .25)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--headless', action='store_true')
    parser.add_argument('--fast',action='store_true',
                        help='Disable viewport drawing while keeping lidar and cameras active')
    parser.add_argument('--realtime',action='store_true',help='Limit simulation to real time')
    parser.add_argument('--cycles', type=int, default=0,
                        help='Deliveries per robot; 0 runs continuously')
    args = parser.parse_args()
    if args.cycles < 0:
        parser.error('--cycles must be nonnegative')
    settings_client=RemoteAPIClient()
    settings_sim=settings_client.require('sim')
    previous_display=settings_sim.getBoolParam(settings_sim.boolparam_display_enabled)
    settings_sim.setBoolParam(settings_sim.boolparam_realtime_simulation,args.realtime)
    if args.fast:
        settings_sim.setBoolParam(settings_sim.boolparam_display_enabled,False)
    stop_event = mp.Event()
    camera = mp.Process(target=run_camera, args=(args.headless, stop_event), name='conveyor-vision')
    bots = [mp.Process(target=general_bot, args=(name, args.cycles), name=name)
            for name in ('Recycle', 'Trash')]
    camera.start()
    for bot in bots:
        bot.start()
    try:
        while any(bot.is_alive() for bot in bots):
            if not camera.is_alive() or any(bot.exitcode not in (None, 0) for bot in bots):
                raise RuntimeError('A worker failed; see its error above')
            time.sleep(.2)
        if any(bot.exitcode != 0 for bot in bots):
            raise RuntimeError('A robot failed; see its error above')
    finally:
        stop_event.set()
        for worker in bots+[camera]:
            worker.join(timeout=3)
            if worker.is_alive():
                worker.terminate()
                worker.join()
        client = RemoteAPIClient()
        try:
            sim = client.require('sim')
            if sim.getSimulationState() != sim.simulation_stopped:
                for name in ('RecycleBot', 'TrashBot'):
                    try:
                        sim.callScriptFunction('stop', sim.getObject('/'+name+'/script1'))
                    except Exception:
                        pass
        finally:
            client.socket.close(linger=0)
            client.context.term()
            if args.fast:
                settings_sim.setBoolParam(settings_sim.boolparam_display_enabled,previous_display)
            settings_client.socket.close(linger=0)
            settings_client.context.term()


if __name__ == '__main__':
    mp.freeze_support()
    main()
