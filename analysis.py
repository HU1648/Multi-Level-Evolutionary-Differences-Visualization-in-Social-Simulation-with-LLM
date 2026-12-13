"""Descriptive comparison of completed, aligned simulation runs."""
from itertools import combinations
import pandas as pd

LEVELS = [-2, -1, 0, 1, 2]

def validate(data):
    runs = data['runs']; states = pd.DataFrame(data['states']); events = pd.DataFrame(data['events'])
    if len({r['run_id'] for r in runs}) != len(runs): raise ValueError('重复 run_id')
    if states.duplicated(['run_id', 'time_step', 'agent_id']).any(): raise ValueError('重复状态')
    if events.duplicated(['run_id', 'event_id']).any(): raise ValueError('重复事件')
    for r in runs:
        if not r.get('complete',False): raise ValueError('未完成运行：'+r['run_id'])
        s = states[states.run_id == r['run_id']]; e = events[events.run_id == r['run_id']]
        expected = {(t, a['agent_id']) for t in range(r['steps'] + 1) for a in r['agents']}
        if set(zip(s.time_step, s.agent_id)) != expected: raise ValueError('状态不完整')
        if set(e.time_step) != set(range(1, r['steps'] + 1)) or len(e) != r['steps']: raise ValueError('事件不完整')
        if not s.opinion.dropna().isin(LEVELS).all(): raise ValueError('观点超出范围')
        ids = {a['agent_id'] for a in r['agents']}
        if not set(e.speaker).issubset(ids) or not set(e.receiver).issubset(ids): raise ValueError('事件角色不在配置中')
        if (e.speaker == e.receiver).any(): raise ValueError('发言者和接收者必须不同')
        for event in e.itertuples():
            before=s[(s.time_step==event.time_step-1)&(s.agent_id==event.receiver)].opinion.iloc[0]
            after=s[(s.time_step==event.time_step)&(s.agent_id==event.receiver)].opinion.iloc[0]
            same=lambda a,b: (pd.isna(a) and pd.isna(b)) or (not pd.isna(a) and not pd.isna(b) and a==b)
            if not same(before,event.before) or not same(after,event.after): raise ValueError('事件与接收者状态不一致')
    return states, events

def macro(states):
    rows = []
    for (run, t), g in states.groupby(['run_id','time_step']):
        valid = g.opinion.dropna(); n = len(valid)
        row = dict(run_id=run, time_step=t, valid_n=n, support=(valid > 0).mean() if n else None, mean=valid.mean() if n else None)
        row.update({f'level_{v}': (valid == v).sum() / n if n else None for v in LEVELS})
        rows.append(row)
    return pd.DataFrame(rows)

def comparable(runs, a, b):
    lookup={r['run_id']:r for r in runs}
    return sorted(lookup[a]['agents'],key=lambda x:x['agent_id']) == sorted(lookup[b]['agents'],key=lambda x:x['agent_id'])

def compare(states, runs):
    m = macro(states); rows = []
    for a, b in combinations(sorted(states.run_id.unique()), 2):
        x=m[m.run_id==a].set_index('time_step'); y=m[m.run_id==b].set_index('time_step')
        if not x.index.equals(y.index) or x[['support','mean']].isna().any().any() or y[['support','mean']].isna().any().any(): continue
        # Each component is in [0,1], equally weighted across features and time.
        d=((x.support-y.support).abs()+(x['mean']-y['mean']).abs()/4)/2
        sa=states[states.run_id==a].set_index(['time_step','agent_id']).opinion
        sb=states[states.run_id==b].set_index(['time_step','agent_id']).opinion
        micro=None
        if comparable(runs,a,b) and sa.index.equals(sb.index) and not sa.isna().any() and not sb.isna().any(): micro=(sa-sb).abs().mean()/4
        rows.append(dict(run_a=a,run_b=b,macro_distance=d.mean(),agent_state_distance=micro))
    return pd.DataFrame(rows)

def windows(states, runs, a, b, length=2):
    if not comparable(runs,a,b): raise ValueError('角色设定不同，无法逐角色比较')
    m=macro(states); x=m[m.run_id==a].set_index('time_step'); y=m[m.run_id==b].set_index('time_step')
    if not x.index.equals(y.index): raise ValueError('时间步不一致')
    sa=states[states.run_id==a].set_index(['time_step','agent_id']).opinion
    sb=states[states.run_id==b].set_index(['time_step','agent_id']).opinion
    if not sa.index.equals(sb.index): raise ValueError('角色或时间步不一致')
    macro_d=((x.support-y.support).abs()+(x['mean']-y['mean']).abs()/4)/2
    micro_d=(sa-sb).abs().groupby(level=0).mean()/4
    return pd.DataFrame([dict(start=int(i),end=int(i+length-1),macro=float(macro_d.loc[i:i+length-1].mean()),micro=float(micro_d.loc[i:i+length-1].mean())) for i in range(int(x.index.min()),int(x.index.max())-length+2)]).sort_values(['micro','macro'],ascending=False)
