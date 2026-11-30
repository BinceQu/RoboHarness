"""RoboDojo episode submission policy. Model text is never a submission."""
from __future__ import annotations
from pathlib import Path
from datetime import datetime
import json,os,time,types

POLICY_ID='ticks_or_net12h_or_fullscore_20261109_v5'
TEN_HOUR_POLICY_ID='ticks_or_net10h_or_fullscore_20261109_v4'
PREVIOUS_POLICY_ID='ticks_or_net8h_or_fullscore_20261109_v3'
LEGACY_POLICY_ID='ticks_or_net4h_or_fullscore_20261108_v2'
POLICY_IDS=(POLICY_ID,TEN_HOUR_POLICY_ID,PREVIOUS_POLICY_ID,LEGACY_POLICY_ID)
LIMIT_S=43200
TEXT=("Evaluation termination rule: this robot episode may finish only when (1) the official action/tick "
      "budget is exhausted, (2) the evaluator confirms 43,200 seconds of net running time, excluding "
      "verified model-service queue time and infrastructure waiting time, or (3) the evaluator confirms full task success (score 1). "
      "A normal final answer, an empty reply, an unparsed/invalid tool call, partial credit, a tool/file/code "
      "error, or your belief that the task is complete does not submit the episode. While none of the three "
      "conditions is confirmed, continue with valid executable robot tools, inspect observations, correct "
      "errors and try again. Read actual steps_used/steps_left; do not invent the remaining budget. "
      "Do not reset the episode or waste ticks with no-op/idle loops. Full success is detected automatically; "
      "you do not need a separate submit tool.")

def read(path):
    try:return json.loads(Path(path).read_text())
    except (OSError,ValueError,TypeError):return {}

def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+f'.{os.getpid()}.{time.monotonic_ns()}.tmp')
    temp.write_text(json.dumps(value,ensure_ascii=False,indent=2));temp.replace(path)

def stamp(value):
    if isinstance(value,(int,float)) and not isinstance(value,bool):return float(value)
    if isinstance(value,str):
        try:return datetime.fromisoformat(value.replace('Z','+00:00')).timestamp()
        except ValueError:pass
    return None

def enabled(manifest):
    return manifest.get('finish_policy',{}).get('id') in POLICY_IDS

def terminal_reason(used,budget,full_success,net_seconds,accounting_ready=True,limit_s=LIMIT_S):
    if full_success:return 'full_score'
    if used>=budget:return 'max_ticks'
    if accounting_ready and net_seconds>=limit_s:return 'net_time_limit'
    return None

def clock(row,policy,used=0,budget=0,full_success=False,now=None):
    now=time.time() if now is None else now
    limit_s=int(policy.get('net_limit_s',14400 if policy.get('id')==LEGACY_POLICY_ID else 28800 if policy.get('id')==PREVIOUS_POLICY_ID else 36000 if policy.get('id')==TEN_HOUR_POLICY_ID else LIMIT_S))
    assert limit_s in (14400,28800,36000,43200)
    agent=Path(row['agent_dir']);starts=[]
    for path in agent.glob('agent*.json'):
        value=stamp(read(path).get('started_at'))
        if value is not None:starts.append(value)
    start=min(starts) if starts else None
    sample=read(policy['telemetry_file']);session=sample.get('sessions',{}).get(row['run_id'])
    effective_limit=(session or {}).get('effective_net_limit_s')
    if effective_limit in (14400,28800,36000,43200):limit_s=max(limit_s,int(effective_limit))
    fresh=0<=now-sample.get('fetched_at',0)<15
    total=0.0 if start is None else max(0,now-start)
    queue=float((session or {}).get('queue_s',0))
    infrastructure=float((session or {}).get('infrastructure_wait_s',0))
    ready=bool(fresh and session is not None and session.get('accounting_ready',False) and session.get('requests',0)>0)
    # Queue data is keyed by a unique episode run_id and persists across API restarts.
    excluded=min(total,max(0,queue)+max(0,infrastructure))
    net=max(0,total-excluded)
    reason=terminal_reason(used,budget,full_success,net,ready,limit_s) if start is not None else None
    return {'id':policy.get('id',POLICY_ID),'at':now,'started_at':start,'net_limit_s':limit_s,
            'wall_elapsed_s':total,'model_queue_s':queue,'infrastructure_wait_s':infrastructure,
            'excluded_wait_s':excluded,'net_elapsed_s':net,'accounting_ready':ready,
            'telemetry_fresh':fresh,'telemetry_requests':(session or {}).get('requests',0),
            'steps_used':int(used),'official_budget':int(budget),'steps_left':max(0,int(budget)-int(used)),
            'full_success':bool(full_success),'terminal_reason':reason}

def workspace_policy(row,policy):
    root=Path(row['workspace']);runtime=root/'.runtime';runtime.mkdir(exist_ok=True)
    value={**policy,'id':policy.get('id',POLICY_ID),'text':policy.get('text',TEXT),'run_id':row['run_id']}
    write(runtime/'evaluation-stop-policy.json',value)
    return value

def publish_clock(row,value):
    write(Path(row['workspace'])/'.runtime/evaluation-clock.json',value)

def hook(command,result):
    root=Path.cwd();policy=read(root/'.runtime/evaluation-stop-policy.json')
    if policy.get('id') not in POLICY_IDS:return result
    policy_text=policy.get('text',TEXT)
    effective_limit=policy.get('net_limit_s',LIMIT_S)
    if command=='context':
        result['text']=result.get('text','')+'\n\n'+policy_text
    elif command=='stop':
        state=read(root/'.runtime/evaluation-clock.json')
        reason=state.get('terminal_reason') if state.get('id') in POLICY_IDS else None
        if reason in ('max_ticks','net_time_limit','full_score'):
            result={}
        else:
            result={'feedback':policy_text+'\n\nNo authorized terminal condition is confirmed. '
                    'Your previous reply did not submit the episode. Execute the next valid tool call now. '
                    +f"Verified ticks: {state.get('steps_used','unknown')} used; {state.get('steps_left','unknown')} left. "
                    +f"Net running time: {state.get('net_elapsed_s','unknown')} / {effective_limit} seconds."}
        with (root/'.runtime/evaluation-stop-checks-v2.jsonl').open('a') as out:
            out.write(json.dumps({'at':time.time(),'id':POLICY_ID,'blocked':bool(result.get('feedback')),
                                  'terminal_reason':reason,'clock':state})+'\n')
    return result

class SimulationPolicy:
    def __init__(self,manifest,rows,env):
        self.active=enabled(manifest);self.manifest=manifest;self.rows=rows;self.env=env;self.clocks={}
        if not self.active:return
        original=env.is_episode_end
        def checked(_env):
            original()
            # Preserve the official failure/reward state but keep the episode available
            # for attempted recovery until a user-authorized terminal condition.
            for slot,row in enumerate(rows):
                value=self.update(slot)
                if not value['terminal_reason'] and _env.end_flag[slot]:
                    _env.end_flag[slot]=False
            return all(_env.end_flag)
        env.is_episode_end=types.MethodType(checked,env)

    def update(self,slot):
        env=self.env;full=bool(env.end_flag[slot] and env.success[slot])
        value=clock(self.rows[slot],self.manifest['finish_policy'],env.take_action_cnt[slot],env.step_lim,full)
        self.clocks[slot]=value;publish_clock(self.rows[slot],value)
        return value

    def expire(self,slot):
        value=self.update(slot)
        if value['terminal_reason']!='net_time_limit':return False
        env=self.env
        rewards=env.reward_manager.get_reward(final_check=True,final_env_ids=[slot])
        env.end_flag[slot]=True;env.success[slot]=bool(rewards[slot]>1-1e-3)
        value=self.update(slot)
        # update gives full success priority if the final official check succeeds.
        return value['terminal_reason'] in ('net_time_limit','full_score')

    def reason(self,slot):
        return self.update(slot) if self.active else {}
