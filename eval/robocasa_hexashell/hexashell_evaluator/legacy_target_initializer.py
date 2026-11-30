"""External target-seed0 initializer; changes selection/reset only.

Do not call from a Hex initializer which will reset again. The caller must
continue with the returned env/observation and preserve its existing Hex robot
controller, actuator backend, physics cadence, tools and official scoring.
"""

TARGET_PAIRS=tuple((i,i) for i in range(1,11))


def target_selection_kwargs():
    return {'obj_instance_split':'target','layout_ids':None,'style_ids':None,
            'layout_and_style_ids':list(TARGET_PAIRS)}


def initialize_target_seed0(task,make_env,base_kwargs):
    """Construct seed0 then exactly two post-constructor reset calls.

    `make_env` is the original robosuite.make and `base_kwargs` comes from the
    frozen Hex backend. No model, GPU or environment work happens on import.
    Returned provenance is an initialization receipt, not an equality claim.
    """
    if any(k in base_kwargs for k in ('demo','states','model_xml')):
        raise ValueError('target seed0 first instance forbids demo/state restoration')
    kwargs=dict(base_kwargs)
    kwargs.update(env_name=task,seed=0,**target_selection_kwargs())
    environment=make_env(**kwargs)
    observations=[]
    for _ in range(2):observations.append(environment.reset())
    return environment,observations[-1],{
        'selector':'old-agentdev-target-seed0-first-instance',
        'seed':0,'post_constructor_reset_calls':2,'demo':None,
        'candidate_layout_style_pairs':[list(p) for p in TARGET_PAIRS],
        'actual_kitchen_pending_env_metadata':True,
        'exact_old_initial_state_equivalence':'unverified until pinned old reference comparison',
        'robot_controller_kwargs_preserved':True,'physics_or_scoring_modified':False}


def make_hex_casa_sim(task,native_source,frozen_code,size=512):
    """Attach the old target selector/two-reset state to the full native CasaSim.

    This function creates a real environment only when explicitly called under
    worker resource admission. It never invokes native CasaSim.reset afterward.
    Initial-state equivalence to the old target runtime remains a measured
    comparison, not an assumption based on matching seed numbers.
    """
    import importlib
    from pathlib import Path
    import sys
    import numpy as np
    source=Path(native_source).resolve();frozen=Path(frozen_code).resolve()
    sys.path.insert(0,str(frozen))
    from hexashell_evaluator.provenance import verify_native
    verify_native(source)
    if (source/'hexashell/benches/robocasa/sim.py').is_symlink():
        raise ValueError('native simulator source must remain pinned')
    package=sys.modules.get('hexashell')
    if package is not None:
        package.__path__.append(str(source/'hexashell'))
        import hexashell.benches.robocasa as casa
        import hexashell.benches as benches
        casa.__path__.append(str(source/'hexashell/benches/robocasa'))
        benches.__path__.append(str(source/'hexashell/benches'))
    else:sys.path.insert(0,str(source))
    from hexashell.benches.armserver import prepare
    prepare()
    native=importlib.import_module('hexashell.benches.robocasa.sim')
    P=native.P;P.task_set(task)
    import robocasa  # noqa: F401, register the native task class.
    import robosuite
    from robosuite.controllers import load_composite_controller_config
    # Preserve native Hex robot/controller/render flags; only target object
    # split, scene candidates, seed0 and the original two-reset order differ.
    kwargs={'robots':P.ROBOT,
        'controller_configs':load_composite_controller_config(controller=None,robot=P.ROBOT),
        'camera_names':list(P.CAMERAS.values()),'camera_widths':int(size),'camera_heights':int(size),
        'has_renderer':False,'has_offscreen_renderer':True,'use_camera_obs':False,'use_object_obs':True,
        'translucent_robot':False,'generative_textures':None,'randomize_cameras':False,'ignore_done':True}
    environment,_,receipt=initialize_target_seed0(task,robosuite.make,kwargs)
    sim=native.CasaSim.__new__(native.CasaSim)
    sim.task=task;sim.size=int(size);sim.split='target';sim.horizon=P.HORIZON[task];sim.env=environment
    sim.model=environment.sim.model._model;sim.data=environment.sim.data._data
    sim.steps=0;sim.success=False;sim.drawn=False
    base=sim.body_world(native.BASE_BODY)
    x,y,yaw=native.planar(base)
    sim.to_start=np.linalg.inv(native.planar_pose(x,y,yaw,float(base[2,3])))
    sim._ids();sim._check_tool_axes()
    meta=environment.get_ep_meta() if hasattr(environment,'get_ep_meta') else {}
    layout,style=int(environment.layout_id),int(environment.style_id)
    sim.facts={'task':task,'seed':0,'split':'target','task_set':P.task_set(task),'seed_set':None,
        'layout_id':layout,'style_id':style,'kitchen':[layout,style],
        'instruction':str(meta.get('lang','')).strip(),'horizon':sim.horizon,'step_s':P.STEP_S,
        'target_initializer_adapter':receipt}
    sim.initialization_adapter_receipt=receipt
    return sim
