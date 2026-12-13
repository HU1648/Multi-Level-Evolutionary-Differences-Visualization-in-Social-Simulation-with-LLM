"""Deterministic fabricated fixture, not a simulation or model output."""
import json
from pathlib import Path

agents=[dict(agent_id=x, persona='合成角色 '+x, initial_opinion=0) for x in ['A','B','C']]
data={'runs':[],'states':[],'events':[]}
for run, target in [('demo_A','A'),('demo_B','B')]:
    data['runs'].append(dict(run_id=run, kind='synthetic', scenario='虚构校园图书馆延长开放时间', model=None, steps=4, agents=agents, seed=None, complete=True, note='手工构造的已知差异，非 LLM 生成'))
    for t in range(5):
        for a in agents:
            changed=t>=2 and a['agent_id']==target
            data['states'].append(dict(run_id=run,time_step=t,agent_id=a['agent_id'],initial_opinion=0,opinion=1 if changed else 0,source='synthetic_fixture',status='updated' if t==2 and changed else ('initial' if t==0 else 'carried_forward')))
    for t in range(1,5):
        receiver=target if t==2 else 'C'; speaker='B' if receiver=='A' else 'A'
        data['events'].append(dict(run_id=run,event_id=f'{run}-{t}',time_step=t,speaker=speaker,receiver=receiver,before=0,after=1 if t==2 else 0,message='[合成] 我们可以讨论延长时间。',reply='[合成] 我会考虑。' if t!=2 else '[合成] 我比较支持。',label_source='synthetic_fixture',error=None,retries=0))
out=Path('data/demo.json'); out.parent.mkdir(exist_ok=True); out.write_bytes((json.dumps(data,ensure_ascii=False,indent=2)+'\n').encode('utf-8'))
print(out)
