"""Real Pi agent, same frozen S12 workspace, no playback or hint injection."""
from pathlib import Path
import hashlib,os,signal,subprocess,sys,time,traceback
from fleet_common import E,H,LOCAL,read,write
from final_hooks import finish_check
def stop(p):
    if p is None or p.poll() is not None:return
    try:os.killpg(p.pid,signal.SIGTERM);p.wait(15)
    except ProcessLookupError:pass
    except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL);p.wait()

def launcher_python(ws,env):
    """Keep the agent resumable when its writable tool interpreter is damaged."""
    primary=ws/'.venv/bin/python'
    probe='import encodings, json'
    error=None
    try:
        check=subprocess.run([str(primary),'-c',probe],cwd=ws,env=env,capture_output=True,timeout=10)
        if check.returncode==0:return primary,env,None
        error=check.stderr.decode(errors='replace')[-2000:]
    except (OSError,subprocess.TimeoutExpired) as exc:error=str(exc)
    # Use this workspace's original bundled runtime and packages. Do not repair
    # or replace the tool interpreter the model changed, or reset its scene.
    packages=ws/'.venv/lib/python3.10/site-packages'
    for candidate in sorted((ws/'.python').glob('*/bin/python3.10')):
        fallback_env={**env,'PYTHONPATH':str(packages)}
        try:
            check=subprocess.run([str(candidate),'-c',probe+'; import numpy, PIL, websockets'],
                                 cwd=ws,env=fallback_env,capture_output=True,timeout=10)
        except (OSError,subprocess.TimeoutExpired):continue
        if check.returncode==0:
            return candidate,fallback_env,{'at':time.time(),'damaged_interpreter':str(primary),
                'interpreter_error':error,'launcher_interpreter':str(candidate),
                'tool_interpreter_modified':False,'same_session':True}
    raise OSError('No usable workspace launcher interpreter: '+str(error))

def record_launch_wait(run,progress,control,event,attempt,exc):
    failure={'state':'infrastructure_wait','at':time.time(),'error':str(exc),'same_session':True,'attempt':attempt}
    write(run/f'launch-error-{attempt}.json',failure);write(progress,failure)
    # A missing interval must never be interpreted as zero infrastructure wait.
    # Leave time termination disabled until the interval is explicitly audited.
    guard=read(run/'launch-wait-accounting.json')
    write(run/'launch-wait-accounting.json',{'accounting_ready':False,
          'since':guard.get('since',failure['at']),'latest_error_at':failure['at'],
          'reason':'unverified_agent_launch_wait','same_session':True})
    write(control,{'event_id':event['event_id'],'state':'running','pid':os.getpid(),'waiting_for_agent_recovery':True})
def main(batch,jobid):
    m=read(batch/'manifest.json');r=m['cases'][0];ws=Path(r['workspace']);run=Path(r['agent_dir']);folder=run/'pi';folder.mkdir(exist_ok=True)
    assert m['hint'] is False and r.get('hint_path') is None and not (ws/'.replay').exists()
    plan=read(E/'PLAN.json');job=next(j for j in plan['jobs'] if j['id']==jobid)
    assert hashlib.sha256(Path(job['prompt_file']).read_bytes()).hexdigest()==job['prompt_sha256']
    result=batch/'results/slot-0.json';control=batch/'controls/slot-0.json';progress=run/'live-agent.json'
    while True:
        if result.exists():return
        event=read(batch/'events/slot-0.json');binding=read(E/'MODEL_BINDING.json')
        write(progress,{'state':'waiting_for_model','ready':event.get('state')=='ready','at':time.time()})
        child=read(batch/'children.json').get('simulator')
        write(batch/'preload-driver-ready.json',{'at':time.time(),'driver_pid':os.getpid(),'job_id':jobid,
              'event_id':event.get('event_id'),'ready':event.get('state')=='ready','simulator':child,
              'actions':sum(read(batch/'phase.json').get('action_counts',[]))})
        release=read(E/'RELEASE.json');member=release.get('members',{}).get(jobid,{})
        individual=release.get('release_policy') in {'individual_scene_ready_after_model_binding', 'isolated_harness_v2_after_model_binding'}
        common=(release.get('state')=='committed' and release.get('fingerprint')==binding.get('fingerprint')
                and child is not None and (individual or (release.get('required')==42 and len(release.get('members',{}))==42
                and member.get('batch_id')==m['id'] and member.get('simulator')==child)))
        if common and event.get('state')=='ready' and binding.get('ready') and binding.get('urls',{}).get(m['execution_host']):
            pid=child['pid']
            try:
                stat=(Path('/proc')/str(pid)/'stat').read_text().rsplit(')',1)[1].split()
                live=stat[0]!='Z' and int(stat[19])==child['start_ticks']
            except OSError:live=False
            if live and time.time()>=release['start_at']:
                write(batch/'release-used.json',{'at':time.time(),'release_id':release['id'],'start_at':release['start_at'],
                      'fingerprint':binding['fingerprint'],'simulator':child});break
        time.sleep(1)
    routes=binding.get('routes',{}).get(m['execution_host']) or [binding['urls'][m['execution_host']]]
    base=routes[int(hashlib.sha256(jobid.encode()).hexdigest(),16)%len(routes)]
    env={k:v for k,v in os.environ.items() if k not in ['PYTHONPATH','PYTHONHOME','RD_REPLAY_IDENTITY','ROBOT_HINT_DIR'] and k.lower() not in ['http_proxy','https_proxy','all_proxy']}
    env.update(ROBOT_TASK=m['task'],ROBOT_RUN_ID=r['run_id'],ROBOT_PI_CONTEXT_WINDOW='262144',ROBOT_PI_MAX_TOKENS='32000',ROBOT_PI_RESERVE_TOKENS='32144',ROBOT_PI_KEEP_RECENT_TOKENS='20000',PYTHONDONTWRITEBYTECODE='1')
    env['PATH']=str(ws/'.venv/bin')+os.pathsep+env.get('PATH','')
    tmp=Path('/tmp')/jobid;tmp.mkdir(mode=0o700,exist_ok=True);env['TMPDIR']=str(tmp)
    write(run/'session-binding.json',{'model':binding['model'],'base_url':base,'checkpoint_fingerprint':binding['fingerprint'],
          'checkpoint':binding.get('checkpoint', binding['model']),'case_id':r['case_id'],'layout_sha256':r['layout_sha256'],'seed':job['seed'],'instance':job['instance'],'effort':'xhigh','hint_enabled':False,'mock_model':False})
    clock_path = LOCAL / 'evaluation-clocks' / r['run_id'] / 'clock.json'
    proc=None;previous=read(run/'agent-started.json');attempt=int(previous.get('attempt',-1))+1;empty=0;last=-1
    try:
        write(control,{'event_id':event['event_id'],'state':'running','pid':os.getpid()})
        while not result.exists():
            feedback = finish_check(clock_path, r['run_id'])
            if not feedback['feedback']:
                time.sleep(1)
                continue
            try:python,launch_env,recovery=launcher_python(ws,env)
            except (OSError,subprocess.TimeoutExpired) as exc:
                record_launch_wait(run,progress,control,event,attempt,exc)
                attempt+=1;time.sleep(15);continue
            if recovery:write(run/f'launcher-recovery-{attempt}.json',recovery)
            command=[str(python),str(E/'pi_launcher.py'),'--workspace',str(ws),'--case-dir',str(folder),
                     '--url',base.removesuffix('/v1').rstrip('/'),'--model',binding['model']]
            resume=any((folder/'pi-sessions').glob('*.jsonl'))
            if resume:command.append('--resume')
            with (run/f'agent-{attempt}.stdout').open('w') as out,(run/f'agent-{attempt}.stderr').open('w') as err:
                try:
                    proc=subprocess.Popen(command,cwd=ws,env=launch_env,stdin=subprocess.PIPE,stdout=out,stderr=err,start_new_session=True)
                    text=Path(job['prompt_file']).read_text() if not resume else feedback['feedback']
                    proc.stdin.write(text.encode());proc.stdin.close()
                except OSError as exc:
                    stop(proc);record_launch_wait(run,progress,control,event,attempt,exc)
                    attempt+=1;time.sleep(15);continue
                started=time.time();ticks=int((Path('/proc')/str(proc.pid)/'stat').read_text().rsplit(')',1)[1].split()[19])
                write(run/('agent.json' if attempt==0 else f'agent.resume-{attempt}.json'),{'started_at':started,'process':{'pid':proc.pid,'start_ticks':ticks}})
                write(run/'agent-started.json',{'pid':proc.pid,'at':started,'attempt':attempt})
                write(control,{'event_id':event['event_id'],'state':'running','pid':proc.pid,'attempt':attempt})
                write(progress,{'state':'running','pid':proc.pid,'at':time.time(),'attempt':attempt})
                while proc.poll() is None and not result.exists():time.sleep(.5)
                if result.exists():stop(proc);break
            ph=read(batch/'phase.json');steps=sum(ph.get('action_counts',[]))
            empty=empty+1 if steps==last else 0;last=steps
            write(run/f'early-stop-{attempt}.json',{'at':time.time(),'steps':steps,'resumed':True,'evaluator_receipt':finish_check(clock_path, r['run_id'])})
            # A model exit, including an empty or invalid reply, never submits
            # the episode. Resume the same scene until the evaluator ends it.
            time.sleep(min(30,2**min(max(1,empty),5)))
            attempt+=1
        write(progress,{'state':'complete','at':time.time(),'attempts':attempt+1})
    except BaseException as exc:
        if not result.exists():write(control,{'event_id':event['event_id'],'state':'error','error':str(exc)})
        write(run/'agent-error.json',{'error':str(exc),'traceback':traceback.format_exc()});raise
    finally:stop(proc)
if __name__=='__main__':
    signal.signal(signal.SIGTERM,lambda s,f:sys.exit(128+s));main(Path(sys.argv[1]),sys.argv[2])
