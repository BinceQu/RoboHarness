"""One simulator, complete live-slot action cohorts and independent Pi agents.

All scenes share a physics clock. Waiting never advances it; layout changes
require a fresh batch, so no neighboring episode receives hidden physics."""
import argparse
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import importlib
import os
from pathlib import Path
import sys
import time
import traceback
import uuid
from common import *
from scoring_identity import expected_env_layout_id, validate_scored_layout
from physics_policy import enforce_physics_policy, PhysicsStepAudit, step_when_ready, FREEZE_POLICY
from action_lease import ActionLease, claim_cohort, discard_cancelled
from model_gate import binding_for
from finish3_policy import SimulationPolicy, enabled as finish3_enabled

sys.path[:0]=[str(ROOT),str(ROOT/'XPolicyLab'),str(ROOT/'shared_sync')]
import logging
# Isaac Lab logs at DEBUG to /tmp/isaaclab/logs; the websockets client then logged every frame (11-05: 98 GiB on
# per host, up to ~3.5 GiB).
for _name in ('websockets','websockets.client','websockets.protocol'):
    logging.getLogger(_name).setLevel(logging.WARNING)
from sync_host import ActionEnvelope, LocalLifecycle, SyncTaskHost
from isaaclab.app import AppLauncher
p=argparse.ArgumentParser()
p.add_argument('--batch',type=Path,required=True)
p.add_argument('--device_id',type=int,required=True)
AppLauncher.add_app_launcher_args(p)
args=p.parse_args()
batch=args.batch
manifest=read(batch/'manifest.json')
FINISH3=finish3_enabled(manifest)
finish3=None
enforce_physics_policy(manifest)
write(batch/'manifest.json',manifest)
rows=manifest['cases']
LEASED=manifest.get('action_lease_policy')=='request_lease_v1'
leases={row['slot']:ActionLease(batch/'leases'/f'slot-{row["slot"]}.json') for row in rows} if LEASED else {}
for row in rows:
    check_case(row)
num_envs=len(rows)
os.environ['ROBODOJO_RUN_ID']=manifest['id']
os.environ['ROBODOJO_INTERFACE_MANUAL']='1'
os.environ['ROBODOJO_INTERFACE_RESULT_ROOT']=str(batch/'videos')
# Moving objects, fluid and support arms all share the clock, not just conveyors. Either every live slot
# steps together (cohort_barrier_v1), or ready slots step while env_freeze holds every other env's state.
STRICT_BARRIER=manifest['physics_policy']!=FREEZE_POLICY
BARRIER='strict' if STRICT_BARRIER else 'ready_freeze'
# Confirmed idle agents time out; pending or unverifiable current requests keep waiting.
IDLE_LIMIT_S=2400
# A refill's global settling steps cannot run beside a live episode.
REFILL=False
def result_file(slot):
    return rows[slot].get('result_file',f'slot-{slot}.json')

def simulation_tick():
    # Read the real Isaac Sim counter; physics_steps below is an action-batch counter.
    sim=getattr(globals().get('env'),'sim',None)
    counter=getattr(getattr(sim,'unwrapped',None),'_sim_step_counter',None)
    return int(counter) if counter is not None else None

def phase(name,**kw):
    kw['simulation_tick']=simulation_tick()
    kw['physics_policy']=manifest['physics_policy']
    kw['hot_refill']=REFILL
    if globals().get('physics_audit') is not None:
        kw['physics_audit']=physics_audit.summary()
    write(batch/'phase.json',{'phase':name,'at':now(),**kw})
    print('[shared-live]',name,kw,flush=True)

phase('app_start',loaded_slots=0)
from env.camera_manager.capture.render_sync import add_zero_delay_kit_args
add_zero_delay_kit_args(args)
app=AppLauncher(args).app
from omegaconf import OmegaConf
from env import global_configs as gc
gc.ROBOTS_PATH=os.environ['RD_SHARED_ROBOTS_PATH']
from src.eval_client.eval_env import create_eval_env
from utils.pipeline_utils import process_config,process_randomization,resolve_random_task_num_envs
from utils.load_file import load_yaml
from safe_action_wait import SafeWsModelClient as WsModelClient
from observation_frame import local_observation

class LocalFrameHost(SyncTaskHost):
    def local(self,slot,observation):
        origin=self.env.robot_manager.scene.env_origins[slot].cpu().numpy()
        return local_observation(observation,origin)

    def observe(self,ids=None):
        return {slot:self.local(slot,obs) for slot,obs in super().observe(ids).items()}

def configuration():
    ec=load_yaml(str(ROOT/'env_cfg/robodojo_interface_arx_x5.yml'))
    ec.update(task_name=manifest['task'],num_envs=num_envs,device_id=args.device_id,eval_batch=True,
              policy_name='SharedSyncV1',additional_info='real-router-pi-batch',seed=manifest['seed'],
              eval_num=num_envs,physx_monitor_enabled=False)
    if manifest.get('case_specs'):
        ec['case_specs'] = manifest['case_specs']
    registry=importlib.import_module(f'task.{gc.BENCHMARK}.task_registry')
    sections={k:load_yaml(str(ROOT/'env_cfg'/k/(ec['config'][k]+'.yml'))) for k in ('sim','scene','camera','robot')}
    cfg=OmegaConf.create({**sections,'task_env':load_yaml(registry.task_config_path(str(ROOT/'task/RoboDojo/config'),manifest['task'])),
                         'eval_cfg':ec,'deploy_cfg':{'policy_name':'SharedSyncV1','port':0}})
    if resolve_random_task_num_envs(manifest['task'],num_envs,cfg.sim)!=num_envs:
        raise ValueError('Unsupported task slot count')
    cfg.sim.scene.num_envs=num_envs
    cfg.sim.seed=([int(row['rng_seed']) for row in manifest['case_specs']]
                  if manifest.get('case_specs') else [0]*num_envs)
    cfg=process_randomization(cfg)
    cfg,_=process_config(cfg,task_name=manifest['task'])
    cfg.camera.default_frequency=ec['observation']['collect_freq']
    for robot in cfg.robot.robots:
        if robot.get('type','target')=='target':
            robot.need_planner=False
    OmegaConf.save(cfg,batch/'effective-config.yml')
    return cfg

events={}
finished=set()
env=None
physics_audit=None
clients=[]
refreshed={}   # slot -> monotonic time of its last published observation
latest={}      # slot -> (version, local observation); written by the owner thread only
aborted=set()  # slots whose collector must stop using its client
pool=ThreadPoolExecutor(max_workers=num_envs,thread_name_prefix='slot')
result={'state':'running','task':manifest['task'],'started_at':now(),'completed':0,
        'physics_policy':manifest['physics_policy'],'hot_refill':REFILL,
        'score_source':'unchanged task rewards and official budget; per-slot final mask'}

def event(slot,state,**kw):
    obj=events.setdefault(slot,{'event_id':uuid.uuid4().hex,'slot':slot,'case_id':rows[slot]['case_id']})
    obj.update(state=state,at=now(),**kw)
    write(batch/'events'/f'slot-{slot}.json',obj)

def cancel_slot(slot,reason):
    if slot in finished:
        return
    env.end_flag[slot]=True
    finished.add(slot)
    state='quota_stop' if reason=='quota_stop' else 'failed'
    write(batch/'results'/result_file(slot),{'state':state,'reason':reason,'case_id':rows[slot]['case_id'],
          'task':manifest['task'],'base_task':rows[slot]['base_task'],'at':now(),'score':None})
    event(slot,state,reason=reason)
    if state=='failed':
        want_refill(slot)

def score_slot(slot):
    if slot in finished:
        return
    row=rows[slot]
    if slot in env.unstable_envs:
        cancel_slot(slot,'unstable')
        return
    if not env.end_flag[slot]:
        raise RuntimeError('Cannot score an unfinished slot')
    finish_clock=finish3.reason(slot) if FINISH3 else {}
    if FINISH3 and not finish_clock.get('terminal_reason'):
        raise RuntimeError('Three-condition policy rejected premature result')
    process_scores=env.reward_manager.get_score() if hasattr(env,'get_score') else None
    score=1.0 if env.success[slot] else float(process_scores[slot])/100 if process_scores is not None else 0.0
    if not 0<=score<=1:
        raise ValueError('Official score outside [0,1]')
    check_case(row)
    if manifest.get('case_specs'):
        spec = env.seed_manager.case_specs[env.current_env_seed_map[slot]]
        if (spec['eval_seed'] != row['official_seed'] or spec['layout_id'] != row['official_layout_id']
                or env.env_seeds[slot] != spec['rng_seed']
                or env.get_eval_seed(slot) != spec['eval_seed']
                or digest(spec['scene_layout']) != row['layout_sha256']):
            raise ValueError('Per-slot scoring identity mismatch')
        detail = {'layout_id':spec['layout_id'], 'eval_seed':spec['eval_seed'],
                  'case_layout_id':row['layout_id'], 'rng_seed':spec['rng_seed']}
    else:
        detail=validate_scored_layout(row,manifest['task'],manifest['seed'],
                                     env.env_seeds[slot],env.seed_manager.seed_info,env.eval_seed)
    detail.update(success=bool(env.success[slot]),score=score)
    # Freeze each score immediately when its official episode terminates.
    write(batch/'results'/result_file(slot),{'state':'complete','case_id':row['case_id'],
          'task':manifest['task'],'base_task':row['base_task'],'slot':slot,'at':now(),
          'score':score,'success':detail['success'],'layout_sha256':row['layout_sha256'],
          'eval_seed':detail['eval_seed'],
          'action_count':env.take_action_cnt[slot],'official_budget':env.step_lim,
          **({'termination_reason':finish_clock['terminal_reason'],'evaluation_clock':finish_clock,'finish_policy_id':finish_clock['id']} if FINISH3 else {}),
          'action_lease_policy':manifest.get('action_lease_policy'),
          'production_policy':manifest.get('production_policy'),
          'hint_path':row.get('hint_path'),
          'physics_policy':manifest['physics_policy'],'physics_audit':physics_audit.summary(),
          'official_result':{'eval_time':1,'score':score*100,'success_rate':float(detail['success']),'details':{'0':detail}}})
    finished.add(slot)
    event(slot,'ended',action_count=env.take_action_cnt[slot])
    try:
        final_obs=host.local(slot,env.get_obs_batch(env_idx_list=[slot],last_frame=True)[0])
        clients[slot].call(func_name='update_obs',obs=final_obs)
        clients[slot].call(func_name='benchmark_control',obs={'command':'close_episode'})
    finally:
        env.save_video(slot,str(batch/'results'/(result_file(slot)[:-5]+'.mp4')),'success' if detail['success'] else 'fail')
    result['completed']+=1
    write(batch/'result.json',result)
    want_refill(slot)

pending={}     # slot -> attempt number of its next refill
requested={}   # slot -> (attempt, spare row) asked from launch.py
def want_refill(slot):
    if not REFILL:
        return
    # Articulations (egg holder, toaster, buttons, laptop) are pooled, not respawned, and the layout manager's
    # global id counter gives the new layout other inst names, so they cannot be reused (11-05 fill_egg_holder:
    # egg_holder_0_287 not in the pool). Only rigid-only scenes are refilled.
    if env.scene_manager._articulation_objects[slot]:
        return
    if REFILL and rows[slot].get('refillable') and not (batch/'stop.json').exists():
        pending[slot]=rows[slot].get('attempt',0)+1

pooled=set()   # case ids already merged from refill-pool.json
def next_spare(slot):
    spares=manifest.setdefault('spares',[])
    for attempt in range(2):
        for i,row in enumerate(spares):
            # Rigid objects are respawned by reload_env_scene here (only articulations are pooled), so any
            # articulation-free case of this task fits; dispatch.py only puts this task's open units in the pool.
            if row.get('refillable'):
                return spares.pop(i)
        # dispatch.py tops up batches/<b>/refill-pool.json when a host runs low on spares.
        fresh=[r for r in read(batch/'refill-pool.json').get('rows',[]) if r['case_id'] not in pooled]
        pooled.update(r['case_id'] for r in fresh)
        spares.extend(fresh)
    return None

def drop_refill(slot):
    pending.pop(slot,None); requested.pop(slot,None)

def service_refills():
    """Advance pending refills: ask launch.py for a prepared identity, then load the case into the slot's env."""
    if not REFILL:
        raise RuntimeError('Mid-episode refill is forbidden by the shared physics policy')
    import hotrefill
    (batch/'refill').mkdir(exist_ok=True)
    if (batch/'stop.json').exists():
        pending.clear(); requested.clear()
        return
    for slot,attempt in list(pending.items()):
        if slot not in requested:
            spare=next_spare(slot)
            if spare is None:
                drop_refill(slot)
                continue
            requested[slot]=(attempt,spare)
            write(batch/'refill'/f'request-slot-{slot}.json',{'slot':slot,'seq':attempt,'row':spare,'at':now()})
            continue
        answer=read(batch/'refill'/f'ready-slot-{slot}.json')
        if answer.get('seq')!=attempt:
            continue
        if answer.get('error'):
            print('[refill] slot',slot,'failed:',answer['error'],flush=True)
            drop_refill(slot)
            continue
        row=answer['row']
        check_case(row)
        register(row)
        release(slot,futures)
        try:
            stable=hotrefill.refill(env,slot,env_id(row))
        except hotrefill.ObjectSetMismatch as exc:
            print('[refill] slot',slot,'object set mismatch; slot closed:',exc,flush=True)
            env.end_flag[slot]=True
            drop_refill(slot)
            continue
        rows[slot]=row
        drop_refill(slot)
        if not stable:
            retired=read(batch/'unstable-cases.json').get('case_ids',[])+[row['case_id']]
            write(batch/'unstable-cases.json',{'at':now(),'case_ids':retired})
            env.end_flag[slot]=True
            finished.add(slot)
            write(batch/'results'/result_file(slot),{'state':'failed','reason':'unstable layout (hot refill)','case_id':row['case_id'],
                  'task':manifest['task'],'base_task':row['base_task'],'at':now(),'score':None})
            pending[slot]=attempt+1
            continue
        hotrefill.camera_cut(env,slot)
        if clients[slot] is not None:
            try:
                clients[slot].close()
            except Exception:
                pass
        client=WsModelClient(url=f"ws://127.0.0.1:{row['port']}",evaluation_id=manifest['id'],
            trial_id=row['run_id'],action_case_id=row['case_id'],request_timeout_s=180,
            cancel_action_wait=lambda slot=slot: slot in aborted or (batch/'stop.json').exists(),max_connect_attempts=5,max_connect_seconds=120)
        clients[slot]=client
        obs=host.observe([slot])
        client.call(func_name='reset')
        client.call(func_name='update_obs',obs=obs[slot])
        identity=client.call(func_name='benchmark_control',obs={'command':'identity'})
        finished.discard(slot); aborted.discard(slot)
        events.pop(slot,None)
        publish(obs)
        event(slot,'ready',episode_id=identity['episode_id'],layout_id=row['layout_id'],attempt=attempt)
        result['refills']=result.get('refills',0)+1
        print('[refill] slot',slot,'attempt',attempt,row['case_id'],flush=True)

def model_request_wait(row, ack, reader=read, proc_root=Path('/proc')):
    """True: current request pending; False: confirmed idle; None: unverifiable.

    Missing, torn or old-PID evidence never proves that a queued request is absent.
    This is liveness evidence only, not a successful reply or an agent action.
    """
    if ack.get('state') != 'running':
        return None
    base = Path(row['agent_dir'])
    name = 'agent.resume-' + str(ack['attempt']) + '.json' if ack.get('attempt') else 'agent.json'
    process = reader(base / name).get('process') or {}
    pid = process.get('pid')
    if not pid or pid != ack.get('pid'):
        return None
    try:
        stat = (proc_root / str(pid) / 'stat').read_text().rsplit(')', 1)[1].split()
    except (OSError, IndexError):
        return None
    start = str(process.get('start_ticks'))
    if len(stat) <= 19 or stat[0] in ('Z', 'X') or stat[19] != start:
        return None
    state = reader(base / 'pi/llm_trace/request_activity.json')
    if (state.get('schema') != 'rd-request-activity-v1' or state.get('pid') != pid
            or str(state.get('start_ticks')) != start or state.get('run_id') != row['run_id']
            or not isinstance(state.get('pending'), list)):
        return None
    for request in state['pending']:
        if (not isinstance(request, dict) or not request.get('id')
                or request.get('router_user') != 'robodojo_session_' + row['run_id']
                or not isinstance(request.get('started_at'), (int, float))
                or not 0 < request['started_at'] <= time.time() + 5):
            return None
    return bool(state['pending'])

def collect_one(slot,generation,sequence):
    client=clients[slot]
    sent=None
    # Official episodes have a step budget, not a wall clock: keep waiting while the agent is
    # still talking to the model; give up only after IDLE_LIMIT_S without a new model request.
    summary=Path(rows[slot]['agent_dir'])/'pi/llm_trace/summary.json'
    requests,last_progress,next_probe=None,time.monotonic(),0
    action=None
    lease_token=None
    next_wait_probe,wait_state=0,None
    while True:
        if time.monotonic()>=next_probe:
            count=read(summary).get('requests')
            if count!=requests:
                requests,last_progress=count,time.monotonic()
            next_probe=time.monotonic()+30
        if not FINISH3 and time.monotonic()-last_progress>IDLE_LIMIT_S:
            if time.monotonic()>=next_wait_probe:
                wait_state=model_request_wait(rows[slot],read(batch/'controls'/f'slot-{slot}.json'))
                write(batch/'model-wait'/f'slot-{slot}.json',{'at':now(),'run_id':rows[slot]['run_id'],
                      'case_id':rows[slot]['case_id'],'request_pending':wait_state,
                      'decision':'confirmed_idle' if wait_state is False else 'preserve_request_or_review',
                      'idle_limit_s':IDLE_LIMIT_S})
                next_wait_probe=time.monotonic()+30
            if wait_state is False:
                break
        if slot in aborted:
            return ('aborted',slot)
        if (batch/'stop.json').exists():
            return ('stop',slot)
        version,obs=latest[slot]
        if version!=sent:
            client.call(func_name='update_obs',obs=obs)
            sent=version
        ack=read(batch/'controls'/f'slot-{slot}.json')
        if ack.get('event_id')!=events[slot]['event_id']:
            client.call(func_name='benchmark_control',obs={'command':'identity'})
            time.sleep(.2)
            continue
        if ack.get('state')=='error':
            return ('error',slot,ack.get('error','agent failure'))
        if action is None:
            if ack['state']=='agent_done' and not FINISH3:
                action=client.call(func_name='benchmark_control',obs={'command':'hold'})
            elif ack['state']=='running':
                actions=client.call(func_name='get_action')
                if actions:
                    if len(actions)!=1:
                        raise ValueError('Expected one atomic action')
                    action=actions[0]
                    if LEASED:
                        action,lease_token=action['action'],action['lease_token']
            else:
                client.call(func_name='benchmark_control',obs={'command':'identity'})
            if action is not None:
                return ActionEnvelope(slot,generation,sequence,action,lease_token)
        time.sleep(.03)
    return ('error',slot,f'agent made no model request for {IDLE_LIMIT_S//60} minutes while no action was pending')

timing={'step_s':0.0,'policy_s':0.0,'steps':0,'answers':0}

def publish(observations):
    stamp=time.monotonic()
    for slot,obs in observations.items():
        latest[slot]=(latest.get(slot,(0,))[0]+1,obs)
        refreshed[slot]=stamp

def release(slot,futures):
    """Stop a slot's collector before the owner thread uses that client."""
    aborted.add(slot)
    future=futures.pop(slot,None)
    if future is not None:
        try:
            future.result(timeout=240)
        except Exception:
            pass

try:
    cfg=configuration()
    phase('construct_environment',loaded_slots=0)
    env=create_eval_env(cfg,app,model_client=LocalLifecycle())
    if int(env.step_lim)!=manifest['budget']:
        raise ValueError('Official budget mismatch')
    def env_id(row):
        if manifest.get('case_specs'):
            return row.get('case_key',row['layout_id'])
        return expected_env_layout_id(row,manifest['task'],manifest['seed'])
    def register(row):
        if manifest.get('case_specs'):
            if digest(env.seed_manager.seed_info[env_id(row)]['scene_layout']) != row['layout_sha256']:
                raise ValueError('Selected per-slot layout content mismatch')
            return
        if env_id(row)!=row['layout_id']:
            path=Path(env.seed_manager.seed_info[env_id(row)]['scene_layout'])
            if digest(path)!=row['layout_sha256']:
                raise ValueError('Selected layout content mismatch')
            return
        if row['source'] in ('demo_recon','objset'):
            # A generated scene (rebuilt demo or object-set layout): register it under its synthetic layout id
            # (>= 100000, never an official id) so the unchanged reset/score path loads it like an eval layout.
            if row['layout_id']<100000 or (row['layout_id'] in env.seed_manager.seed_info
                                           and env.seed_manager.seed_info[row['layout_id']].get('scene_layout')!=row['layout_path']):
                raise ValueError('Synthetic layout id collides with an official layout')
            env.seed_manager.seed_info[row['layout_id']]={'scene_layout':row['layout_path']}
        path=Path(env.seed_manager.seed_info[row['layout_id']]['scene_layout'])
        if digest(path)!=row['layout_sha256'] or digest(row['layout_path'])!=row['layout_sha256']:
            raise ValueError('Selected layout content mismatch')
    for row in rows:
        register(row)
    ids=[env_id(r) for r in rows]
    for _name in ('websockets','websockets.client','websockets.protocol'):
        logging.getLogger(_name).setLevel(logging.WARNING)
    host=LocalFrameHost(env)
    phase('reset',loaded_slots=0,layout_ids=ids)
    generated=any(r['source'] in ('demo_recon','objset') for r in rows)
    spares=list(manifest.get('spares',[]))
    def load(fn, layout_ids):
        """Reset or rebuild; RoboDojo raises UnStableError when every scene is unstable: then all slots need spares."""
        try:
            return fn(layout_ids,allow_unstable=generated), False
        except Exception as exc:
            if type(exc).__name__!='UnStableError' or not spares:
                raise
            return None, True
    observations,all_unstable=load(host.reset,ids)
    # Slots whose generated scene fails the official stability check take a spare case and the whole scene is
    # rebuilt (the official close + reset path) before any agent starts, so no slot stays empty (user 11-04).
    for attempt in range(3):
        bad=[r['slot'] for r in rows] if all_unstable else [r['slot'] for r in rows if r['slot'] not in host.active]
        if not bad or not spares:
            break
        retired=read(batch/'unstable-cases.json').get('case_ids',[])+[rows[slot]['case_id'] for slot in bad]
        write(batch/'unstable-cases.json',{'at':now(),'case_ids':retired})
        for slot in bad:
            if not spares:
                break
            spare=spares.pop(0)
            for key in ('slot','run_id','agent_dir','workspace','port'):
                if key in rows[slot]:
                    spare[key]=rows[slot][key]
            check_case(spare)
            register(spare)
            rows[slot]=spare
        manifest['cases']=rows; manifest['spares']=spares
        write(batch/'manifest.json',manifest)
        ids=[env_id(r) for r in rows]
        phase('reset',loaded_slots=0,layout_ids=ids,spare_round=attempt+1,replaced=bad)
        observations,all_unstable=load(host.rebuild,ids)
    if all_unstable:
        raise RuntimeError('every scene unstable and no spares left')
    physics_audit=PhysicsStepAudit(host,batch/'physics-steps.jsonl')
    if not STRICT_BARRIER:
        from env_freeze import EnvFreezer, UnsupportedFreeze, install_restore_hook
        try:
            physics_audit.freezer=EnvFreezer(env)
        except Exception as exc:  # UnsupportedFreeze or a host whose physics views differ
            # Before any agent action: fall back to the complete-cohort barrier for this whole batch.
            write(batch/'freeze-inventory.json',{'at':now(),'unsupported':f'{type(exc).__name__}: {exc}','fallback':'cohort_barrier_v1'})
            STRICT_BARRIER,BARRIER=True,'strict'
            manifest['physics_policy']=result['physics_policy']='cohort_barrier_v1'
            write(batch/'manifest.json',manifest)
        else:
            install_restore_hook(env,physics_audit.freezer)
            write(batch/'freeze-inventory.json',{'at':now(),**physics_audit.freezer.inventory})
    if manifest.get('round_id'):
        from preload_evidence import save_initial
        save_initial(batch, manifest, env, observations)
    write(batch/'observation-frame.json',{'frame':'per-environment; camera extrinsics match existing local EEF poses',
          'origins':env.robot_manager.scene.env_origins.cpu().numpy().tolist(),
          'head_camera_positions':{i:obs['vision']['cam_head']['extrinsic_matrix'][:3,3].tolist() for i,obs in observations.items()}})
    for row in rows:
        slot=row['slot']
        if slot not in host.active:
            clients.append(None)  # rebuilt scene failed the official stability check: no agent, no score
            cancel_slot(slot,'unstable rebuilt layout')
            continue
        client=WsModelClient(url=f"ws://127.0.0.1:{row['port']}",evaluation_id=manifest['id'],
            trial_id=row['run_id'],action_case_id=row['case_id'],request_timeout_s=180,
            cancel_action_wait=lambda slot=slot: slot in aborted or (batch/'stop.json').exists(),max_connect_attempts=2,max_connect_seconds=60)
        clients.append(client)
        client.call(func_name='reset')
        client.call(func_name='update_obs',obs=observations[slot])
        identity=client.call(func_name='benchmark_control',obs={'command':'identity'})
        event(slot,'ready',episode_id=identity['episode_id'],layout_id=row['layout_id'])
    publish(observations)
    phase('active',loaded_slots=num_envs,active_slots=len(host.active),action_counts=list(env.take_action_cnt))
    next_status=next_quota=next_validation=next_waiting_status=0
    quota=False
    stopping=False
    futures={}   # slot -> collector future
    ready={}     # slot -> ActionEnvelope waiting for the next physics step
    steps=0
    def settle():
        for slot in range(num_envs):
            if env.end_flag[slot] and slot not in finished:
                release(slot,futures)
                ready.pop(slot,None)
                score_slot(slot)
    finish3=SimulationPolicy(manifest,rows,env)
    # Match the official episode loop: termination is checked before admitting another action.
    env.is_episode_end()
    settle()
    physics_audit.assert_idle()
    while (host.active or pending) and not stopping:
        physics_audit.assert_idle()
        if (batch/'stop.json').exists():
            break
        if manifest.get('round_id') and not binding_for(manifest):
            if time.monotonic() >= next_waiting_status:
                phase('preloaded_waiting_for_model',loaded_slots=num_envs,active_slots=len(host.active),
                      action_counts=list(env.take_action_cnt))
                next_waiting_status=time.monotonic()+30
            time.sleep(2)
            continue
        if FINISH3:
            for slot in list(host.active):
                value=finish3.update(slot)
                if value['terminal_reason']=='net_time_limit':
                    release(slot,futures);ready.pop(slot,None)
                    finish3.expire(slot)
                    score_slot(slot)
            if not host.active:break
        # Operator test hook: end a slot without resetting any neighboring episode.
        for req in (batch/'controls').glob('force-end-slot-*.json'):
            slot=int(req.name[len('force-end-slot-'):-5])
            req.unlink(missing_ok=True)
            if slot not in finished:
                release(slot,futures); ready.pop(slot,None)
                cancel_slot(slot,'operator test end')
        if pending:
            service_refills()
            if not host.active:
                time.sleep(.2)
                continue
        # Object-set hosts: dispatch.py offloads per unit (score sum 5/n over both campaigns) and writes stop.json;
        # the task-total rule (> 3) here counts old official-layout results and stopped them at once (11-04).
        if time.monotonic()>=next_quota and not manifest.get('round_id') and manifest.get('case_source')!='objset':
            quota=scores().get(rows[0]['base_task'],0)>3.0
            next_quota=time.monotonic()+30
            if quota:
                write(batch/'stop.json',{'reason':'quota_stop','at':now()})
                break
        for slot in host.active:
            if slot not in futures and slot not in ready:
                futures[slot]=pool.submit(collect_one,slot,host.generation,host.slot_seq[slot])
        if futures:
            # Completed collectors wake immediately; idle polling only checks controls.
            wait(list(futures.values()),timeout=.5,return_when=FIRST_COMPLETED)
        for slot,future in list(futures.items()):
            if not future.done():
                continue
            del futures[slot]
            try:
                answer=future.result()
            except Exception as exc:
                write(batch/'rpc-errors'/f'slot-{slot}.json', {
                    'at':now(), 'error':f'{type(exc).__name__}: {exc}',
                    'traceback':traceback.format_exc(), 'run_id':rows[slot]['run_id'],
                    'classification':'infrastructure_error_no_score'})
                answer=('error',slot,f'{type(exc).__name__}: {exc}')
            if isinstance(answer,ActionEnvelope):
                ready[slot]=answer
                # Observation publish -> action answer, including agent think time between tools.
                timing['policy_s']+=time.monotonic()-refreshed.get(slot,time.monotonic())
                timing['answers']+=1
            elif answer[0]=='error':
                cancel_slot(slot,answer[2])
            elif answer[0]=='stop':
                stopping=True
        for slot in list(ready):
            if slot not in host.active:
                del ready[slot]
        if time.monotonic()>=next_status:
            if LEASED:
                rejected=discard_cancelled(leases,ready)
                if rejected:
                    print('[cancelled-actions]',rejected,flush=True)
            if STRICT_BARRIER:
                # Action-ready slots must retain evaluator heartbeats while slower agents think.
                for slot in ready:
                    clients[slot].call(func_name='benchmark_control',obs={'command':'identity'})
            phase('active',loaded_slots=num_envs,active_slots=len(host.active),waiting_slots=sorted(futures),
                  action_ready_slots=sorted(ready),action_counts=list(env.take_action_cnt),
                  barrier=BARRIER,physics_steps=steps,
                  mean_step_s=round(timing['step_s']/max(1,timing['steps']),3),
                  mean_policy_s=round(timing['policy_s']/max(1,timing['answers']),3),
                  mean_slots_per_step=round(timing['answers']/max(1,timing['steps']),2))
            next_status=time.monotonic()+2
        if stopping or (batch/'stop.json').exists() or not ready:
            continue
        started=time.monotonic()
        if LEASED and (set(ready)==set(host.active) or not STRICT_BARRIER):
            with claim_cohort(leases,list(ready.values())) as invalid:
                for slot in invalid:
                    ready.pop(slot,None)
                observations=None if invalid else step_when_ready(host,ready,physics_audit)
        else:
            observations=step_when_ready(host,ready,physics_audit)
        if observations is None:
            continue
        publish(observations)
        timing['step_s']+=time.monotonic()-started
        timing['steps']+=1
        steps+=1
        if time.monotonic()>=next_validation:
            write(batch/'live_validation.json',{'at':now(),'real_policy_actions':list(env.take_action_cnt),
                  'physics_steps':steps,'simulation_tick':simulation_tick(),
                  'barrier':BARRIER,'slots':num_envs,'physics_audit':physics_audit.summary(),
                  'physics_policy':manifest['physics_policy'],'hot_refill':REFILL})
            next_validation=time.monotonic()+10
        before=result['completed']
        settle()
        physics_audit.assert_idle()
        if result['completed']!=before and manifest.get('case_source')!='objset' and scores().get(rows[0]['base_task'],0)>3:
            quota=True
            write(batch/'stop.json',{'reason':'quota_stop','at':now()})
            break
    for slot in list(futures):
        release(slot,futures)
    for slot in list(host.active):
        cancel_slot(slot,'quota_stop' if quota else read(batch/'stop.json').get('reason','operator_stop'))
    physics_audit.assert_idle()
    result.update(state='complete',ended_at=now(),quota_stop=quota,action_counts=list(env.take_action_cnt))
    phase('complete',loaded_slots=0,completed=result['completed'])
except BaseException as exc:
    result.update(state='failed',error=f'{type(exc).__name__}: {exc}',traceback=traceback.format_exc(),ended_at=now())
    phase('failed',loaded_slots=0,error=result['error'])
    traceback.print_exc()
finally:
    if physics_audit is not None:
        result['physics_audit']=physics_audit.summary()
        physics_audit.close()
    write(batch/'stop.json',read(batch/'stop.json') or {'reason':'simulator_exit','at':now()})
    write(batch/'result.json',result)
    pool.shutdown(wait=False,cancel_futures=True)
    for client in clients:
        if client is not None:
            client.close()
    if env:
        env.close()
    app.close()
sys.exit(0 if result['state']=='complete' else 1)
