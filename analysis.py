"""Validate records before comparing aligned, fully observed trajectories."""
from itertools import combinations
import json
import pandas as pd

LEVELS = [-2, -1, 0, 1, 2]
CONFIG = ("kind","scenario","model","provider","prompt_version","temperature","memory",
          "interaction_rule","enable_thinking","response_format","max_output_tokens_per_request",
          "max_retries","steps")


def comparable(runs, a, b):
    lookup = {r["run_id"]: r for r in runs}
    left, right = lookup[a], lookup[b]
    return (all(left.get(k)==right.get(k) for k in CONFIG) and
            sorted(left["agents"],key=lambda x:x["agent_id"])==sorted(right["agents"],key=lambda x:x["agent_id"]))


def same(a,b):
    return pd.isna(a) and pd.isna(b) or not pd.isna(a) and not pd.isna(b) and a==b


def validate(data):
    runs = data["runs"]
    ids = {r["run_id"] for r in runs}
    if len(ids)!=len(runs) or not runs:
        raise ValueError("运行 ID 重复或无运行")
    states = pd.DataFrame(data["states"])
    events = pd.DataFrame(data["events"]) if data["events"] else pd.DataFrame(columns=[
        "run_id","event_id","time_step","speaker","receiver","before","after","message","reply","label_source"])
    if set(states.run_id)!=ids or not set(events.run_id)<=ids:
        raise ValueError("未知运行或缺少初始状态")
    if states.duplicated(["run_id","time_step","agent_id"]).any() or events.event_id.duplicated().any():
        raise ValueError("重复状态或事件标识")
    quality = {}
    for r in runs:
        run = r["run_id"]
        s = states[states.run_id==run]
        e = events[events.run_id==run].sort_values("time_step")
        initial = {a["agent_id"]:a["initial_opinion"] for a in r["agents"]}
        if len(initial)!=len(r["agents"]) or not initial or not all(type(v) is int and v in LEVELS for v in initial.values()):
            raise ValueError("角色配置错误")
        if len(e)>r["steps"] or list(e.time_step)!=list(range(1,len(e)+1)):
            raise ValueError("事件时间步不连续")
        grid = s.set_index(["time_step","agent_id"])
        expected = {(t,a) for t in range(len(e)+1) for a in initial}
        if set(grid.index)!=expected or not s.opinion.dropna().isin(LEVELS).all():
            raise ValueError("状态表覆盖或标签范围错误")
        issues = []
        for agent,v in initial.items():
            if not same(grid.loc[(0,agent),"opinion"],v) or not (s[s.agent_id==agent].initial_opinion==v).all():
                raise ValueError("初始观点不匹配")
        for ev in e.itertuples():
            t,x,y = ev.time_step,ev.speaker,ev.receiver
            if x==y or x not in initial or y not in initial:
                raise ValueError("配对角色错误")
            if not same(grid.loc[(t-1,y),"opinion"],ev.before) or not same(grid.loc[(t,y),"opinion"],ev.after):
                raise ValueError("事件与状态不一致")
            if any(not same(grid.loc[(t-1,a),"opinion"],grid.loc[(t,a),"opinion"]) for a in initial if a!=y):
                raise ValueError("非接收者观点意外改变")
            if not isinstance(ev.message,str) or not ev.message.strip() or not isinstance(ev.reply,str) or not ev.reply.strip():
                issues.append("缺少正文")
            if r.get("prompt_version")=="campus-v2":
                logs = [q for q in r["requests"] if q["time_step"]==t and q["status"]=="ok"]
                if len(logs)!=2 or not ev.valid:
                    issues.append("无效事件")
                else:
                    send,receive = logs
                    obj = json.loads(receive["raw_text"])
                    if (send["role"]!="speaker" or receive["role"]!="receiver" or
                        send["raw_text"].strip()!=ev.message or receive["raw_text"]!=ev.reply or
                        type(obj.get("opinion")) is not int or obj["opinion"] not in LEVELS or not same(obj["opinion"],ev.after)
                        or not isinstance(obj.get("reply"),str) or not obj["reply"].strip()
                        or ev.label_source!="model_self_report"):
                        raise ValueError("请求原文、来源与事件不一致")
                    for a in initial:
                        row = grid.loc[(t,a)]
                        status, source = ("updated","model_self_report") if a==y else ("carried_forward","carried_forward")
                        if row.status!=status or row.source!=source:
                            raise ValueError("状态来源与接收事件不一致")
        if not r.get("complete") or len(e)!=r["steps"]:
            issues.append("未按计划完成")
        if s.opinion.isna().any():
            issues.append("覆盖率不足")
        if r.get("kind")!="synthetic":
            if r.get("prompt_version")!="campus-v2":
                issues.append("历史质量案例")
            elif (not r.get("flow_finished") or not r.get("eligible") or r["model"]!="qwen4-max"
                  or r.get("provider")!="百炼北京" or any(k not in r for k in CONFIG)):
                issues.append("配置或质量门槛未通过")
            if r.get("prompt_version")=="campus-v2":
                requests=r.get("requests",[])
                if (r.get("calls")!=len(requests) or
                    any(q.get("time_step") not in range(1,r["steps"]+1) for q in requests)):
                    issues.append("请求计数或时间不匹配")
                if any(q.get("status")=="ok" and (not q.get("response_id") or q.get("seconds") is None)
                       for q in requests):
                    issues.append("缺少请求标识或耗时")
            for q in r.get("requests",[]):
                if (q.get("model")!="qwen4-max" or q.get("finish_reason")!="stop" or
                    any(type(q.get(k)) is not int for k in ("input_tokens","output_tokens"))):
                    issues.append("请求质量不足")
        quality[run] = "、".join(dict.fromkeys(issues)) or "合格"
    states.attrs["quality"] = quality
    return states, events


def macro(states):
    rows = []
    for (rid,t),g in states.groupby(["run_id","time_step"]):
        valid = g.opinion.dropna()
        n = len(valid)
        row = dict(run_id=rid,time_step=t,valid_n=n,total_n=len(g),coverage=n/len(g),
                   missing_fraction=1-n/len(g),support=(valid>0).mean() if n else None,
                   mean=valid.mean() if n else None)
        row.update({f"level_{v}":(valid==v).sum()/n if n else None for v in LEVELS})
        rows.append(row)
    return pd.DataFrame(rows)


def aligned(states,runs,a,b):
    if not comparable(runs,a,b):
        raise ValueError("配置、角色或时间长度不匹配")
    grids = []
    for rid in (a,b):
        quality = states.attrs.get("quality",{}).get(rid)
        if quality!="合格":
            raise ValueError(quality or "未经校验")
        g = states[states.run_id==rid].pivot(index="time_step",columns="agent_id",values="opinion").sort_index()
        if g.isna().any().any():
            raise ValueError("要求逐步覆盖率 100%")
        grids.append(g)
    x,y = grids
    if not x.index.equals(y.index) or not x.columns.equals(y.columns):
        raise ValueError("网格不匹配")
    return x,y


def distances(x,y):
    support = ((x>0).mean(axis=1)-(y>0).mean(axis=1)).abs()
    mean = (x.mean(axis=1)-y.mean(axis=1)).abs()/4
    return (support+mean)/2,(x-y).abs().mean(axis=1)/4


def changes(grid):
    delta = grid.diff().iloc[1:]
    return delta, set(delta.columns[delta.ne(0).any()])


def compare(states,runs):
    rows = []
    for a,b in combinations(sorted(states.run_id.unique()),2):
        try:
            x,y = aligned(states,runs,a,b)
        except ValueError:
            continue
        group,individual = distances(x,y)
        _,left = changes(x)
        _,right = changes(y)
        rows.append(dict(run_a=a,run_b=b,macro_distance=group.mean(),agent_state_distance=individual.mean(),
                         changed_role_disagreement=len(left^right),coverage=1.0))
    return pd.DataFrame(rows)


def windows(states,runs,a,b,length=2):
    x,y = aligned(states,runs,a,b)
    if not 1<=length<=len(x):
        raise ValueError("窗口长度超出范围")
    group,individual = distances(x,y)
    # First time point has no transition: both runs start with identical roles.
    delta = (x.diff().iloc[1:]-y.diff().iloc[1:]).abs().mean(axis=1)/8
    delta.loc[0]=0
    rows = []
    for first in range(len(x)-length+1):
        last=first+length-1
        rows.append(dict(start=first,end=last,macro=group.loc[first:last].mean(),
                         micro=individual.loc[first:last].mean(),change=delta.loc[first:last].mean(),
                         coverage=1.0,valid_events_per_run=length-int(first==0)))
    return pd.DataFrame(rows).sort_values(["micro","macro","start"],ascending=[False,False,True])
