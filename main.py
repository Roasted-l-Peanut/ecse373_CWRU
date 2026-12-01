import argparse

# run robots and camera in separate processes
import multiprocessing as mp

import time

from coppeliasim_zmqremoteapi_client import RemoteAPIClient
from navigate import Navigator


# wait for the picker to reach a certain state
def wait_picker(sim, picker, predicate, timeout=90):
    start = sim.getSimulationTime()
    previous = None
    while sim.getSimulationState() != sim.simulation_stopped:
        status = sim.callScriptFunction('status', picker)

        # print state changes
        if status['state'] != previous:
            print(f"{status['robot']}: {status['state']}", flush=True)
            previous = status['state']

        # catch picker errors
        if status['state'] == 'fault':
            raise RuntimeError(f"{status['robot']}: {status['failure']}")

        if predicate(status):
            return status

        # stop waiting if the timeout is reached
        if sim.getSimulationTime()-start > timeout:
            raise RuntimeError(f"{status['robot']}: wait timed out in {status['state']}")
        time.sleep(.1)

    raise RuntimeError('Simulation stopped')


# run a picker command and check for errors
def checked_call(sim, picker, function):
    result = sim.callScriptFunction(function, picker)
    if isinstance(result, (tuple, list)):
        ok, reason = result
    else:
        ok, reason = result, function+' rejected'
    if not ok:
        raise RuntimeError(reason)


# handle pickup delivery and return for one robot
def general_bot(bot, cycles=0):
    client = RemoteAPIClient()
    sim = client.require('sim')
    drive = None
    phase='startup'
    try:
        # wait for simulation startup
        while (sim.getSimulationState() == sim.simulation_stopped
               or sim.getSimulationTime() == 0):
            time.sleep(.1)

        # get robot and scene object handles
        name = bot+'Bot'
        robot = sim.getObject('/'+name)
        picker = sim.getObject('/'+name+'Picker')
        drive = sim.getObject('/'+name+'/script1')
        pickup = sim.getObject('/'+bot+'PickupPark')
        park = sim.getObject('/'+bot+'Park')
        lidar = sim.getObject('/'+name+'Lidar')

        # initialize navigation
        nav = Navigator(sim, robot, pickup, None, drive, lidar, [])

        # prepare picker for pickup
        checked_call(sim, picker, 'startTravel')
        wait_picker(sim, picker, lambda s: s['ready_for_navigation'])

        completed = 0

        # aisle entry and exit waypoints
        route = [sim.getObject('/'+bot+'AisleEntry'),
                 sim.getObject('/'+bot+'AisleExit')]

        # repeat deliveries until the cycle limit is reached
        while not cycles or completed < cycles:

            # navigate to pickup station
            phase='dock_at_pickup'
            nav.set_target(pickup)
            nav.nav_to()

            # start pickup
            checked_call(sim, picker, 'resumePickup')

            # wait for pickup and arm folding to finish
            phase='pick_and_fold'
            wait_picker(sim, picker, lambda s: s['state'] == 'carrying'
                        and s['ready_for_navigation'])

            # travel through the aisle
            for waypoint in route:
                phase='travel_to_bin_via_aisle'
                nav.set_target(waypoint)
                nav.nav_to(align=False)

            # navigate to drop-off station
            nav.set_target(park)
            phase='dock_at_bin'
            nav.nav_to()

            # start drop-off
            checked_call(sim, picker, 'beginDropoff')

            # wait for item release and arm folding
            phase='release_and_fold'
            wait_picker(sim, picker, lambda s: s['state'] == 'traveling'
                        and s['ready_for_navigation'], timeout=65)

            completed += 1
            print(f'{name}: delivered {completed} item(s); returning to pickup', flush=True)

            # return through the aisle
            for waypoint in reversed(route):
                phase='return_via_aisle'
                nav.set_target(waypoint)
                nav.nav_to(align=False)

            # return to pickup station
            nav.set_target(pickup)
            phase='return_to_pickup'
            nav.nav_to()

        print(f'{name}: cycle complete; parked folded at pickup', flush=True)

    except Exception as error:
        import json
        from pathlib import Path

        # save error details and the phase where failure occurred
        failure={'robot':bot+'Bot','phase':phase,'error':str(error)}

        # include recent navigation history if available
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
        # stop navigation and close connection
        if drive is not None:
            try:
                sim.callScriptFunction('stop', drive)
            except Exception:
                pass
        client.socket.close(linger=0)
        client.context.term()


# handle conveyor camera processing
def run_camera(headless, stop_event):
    from vision import Vision
    with Vision(headless=headless) as vision:
        while not stop_event.is_set():

            # wait for simulation startup
            if vision.sim.getSimulationState() == vision.sim.simulation_stopped:
                time.sleep(.1)
                continue

            active=False

            # check conveyor controllers for objects
            for controller in vision.controllers:
                status = vision.sim.callScriptFunction('status', controller)
                if status['state'] in ('waiting', 'approach', 'descend'):
                    active=True
                    vision.process_controller(controller)

            # allow manual shutdown with q or escape
            if not headless:
                import cv2
                if cv2.waitKey(1) & 0xff in (ord('q'), 27):
                    stop_event.set()

            # adjust camera polling rate based on activity
            time.sleep(.03 if active else .25)


def main():
    parser = argparse.ArgumentParser()

    # simulation options
    parser.add_argument('--headless', action='store_true')
    parser.add_argument('--fast',action='store_true',
                        help='Disable viewport drawing while keeping lidar and cameras active')
    parser.add_argument('--realtime',action='store_true',help='Limit simulation to real time')
    parser.add_argument('--cycles', type=int, default=0,
                        help='Deliveries per robot; 0 runs continuously')
    args = parser.parse_args()

    if args.cycles < 0:
        parser.error('--cycles must be nonnegative')

    # save current display settings and apply simulation options
    settings_client=RemoteAPIClient()
    settings_sim=settings_client.require('sim')
    previous_display=settings_sim.getBoolParam(settings_sim.boolparam_display_enabled)
    settings_sim.setBoolParam(settings_sim.boolparam_realtime_simulation,args.realtime)

    # disable viewport drawing for faster simulation
    if args.fast:
        settings_sim.setBoolParam(settings_sim.boolparam_display_enabled,False)

    # create camera and robot processes
    stop_event = mp.Event()
    camera = mp.Process(target=run_camera, args=(args.headless, stop_event), name='conveyor-vision')
    bots = [mp.Process(target=general_bot, args=(name, args.cycles), name=name)
            for name in ('Recycle', 'Trash')]

    camera.start()
    for bot in bots:
        bot.start()

    try:
        # monitor robot and camera processes
        while any(bot.is_alive() for bot in bots):
            if not camera.is_alive() or any(bot.exitcode not in (None, 0) for bot in bots):
                raise RuntimeError('A worker failed; see its error above')
            time.sleep(.2)

        if any(bot.exitcode != 0 for bot in bots):
            raise RuntimeError('A robot failed; see its error above')

    finally:
        # stop and clean up all processes
        stop_event.set()
        for worker in bots+[camera]:
            worker.join(timeout=3)
            if worker.is_alive():
                worker.terminate()
                worker.join()

        # stop both robot drive scripts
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
            # close connections and restore display settings
            client.socket.close(linger=0)
            client.context.term()
            if args.fast:
                settings_sim.setBoolParam(settings_sim.boolparam_display_enabled,previous_display)
            settings_client.socket.close(linger=0)
            settings_client.context.term()


if __name__ == '__main__':
    # initialize multiprocessing
    mp.freeze_support()
    main()