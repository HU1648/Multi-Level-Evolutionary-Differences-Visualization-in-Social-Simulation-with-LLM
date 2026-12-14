"""Offline audit of retained runs. Emits a shareable aggregate, without credentials or reasoning text."""
import argparse
from collections import Counter
import json
from pathlib import Path
from analysis import validate, compare, windows


def audit(root):
    data = {"runs":[],"states":[],"events":[]}
    records = []
    for p in sorted(root.glob("real_*/run.json")):
        d=json.loads(p.read_text(encoding="utf8"))
        s,_=validate(d)
        r=d["runs"][0]
        logs=r["requests"]
        entry=dict(run_id=r["run_id"],version=r.get("prompt_version"),seed=r["seed"],agents=len(r["agents"]),
                   steps=r["steps"],observed_events=len(d["events"]),started=r["started"],
                   seconds=r.get("elapsed_seconds"),quality=s.attrs["quality"][r["run_id"]],
                   attempts=len(logs),retries=r.get("retries"),model_ids=sorted({q.get("model") or "unknown" for q in logs}),
                   finishes=dict(Counter(q.get("finish_reason") or "unknown" for q in logs)),
                   errors=dict(Counter(q["error_type"] for q in logs if q.get("error_type"))),
                   status=dict(Counter(q.get("status","v1") for q in logs)))
        for k in ("input_tokens","output_tokens","reasoning_tokens"):
            values=[q.get(k) for q in logs]
            entry[k]=sum(values) if all(i is not None for i in values) else None
        records.append(entry)
        for k in data:
            data[k].extend(d[k])
    if not records:
        return {"runs":[],"pairs":[]}
    states,_=validate(data)
    pairs=compare(states,data["runs"])
    intervals=[]
    for p in pairs.itertuples():
        for width in (1,2,4):
            if width > states.loc[states.run_id==p.run_a,"time_step"].nunique():
                continue
            scores=windows(states,data["runs"],p.run_a,p.run_b,width)
            for field in ("macro","micro","change"):
                top=scores.sort_values([field,"start"],ascending=[False,True]).iloc[0]
                intervals.append(dict(pair=[p.run_a,p.run_b],width=width,feature=field,
                                      start=int(top.start),end=int(top.end),score=float(top[field])))
    return {"runs":records,"pairs":pairs.to_dict("records"),"windows":intervals,"bill_cny":None}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--results",type=Path,default=Path("results"))
    args=parser.parse_args()
    print(json.dumps(audit(args.results),ensure_ascii=False,indent=2))
