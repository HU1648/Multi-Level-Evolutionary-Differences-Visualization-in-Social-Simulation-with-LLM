"""Sequential Beijing Bailian experiments. Start on a private interactive terminal."""
import argparse
from datetime import datetime, timezone
import getpass
import json
import os
from pathlib import Path
import random
import sys
import time
import uuid

from openai import OpenAI

MODEL = "qwen4-max"
ENDPOINT = "https://dashscope.aliyuncs.com/compatible-mode/v1"
TOPIC = "某校园正在讨论是否延长图书馆开放时间。"
ROSTER = [("夜间学习的学生", 1), ("关注预算的学生", -1), ("尚未决定的学生", 0),
          ("通勤的学生", -1), ("常用自习室的研究生", 2), ("图书馆学生助理", 0)]
LIMIT = 256
FIELDS = ("input_tokens", "output_tokens", "reasoning_tokens")


def now():
    return datetime.now(timezone.utc).isoformat()


def save(path, data):
    """Atomic checkpoint in a private run directory, including in-flight requests."""
    pending = path.with_suffix(".tmp")
    with pending.open("w", encoding="utf8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
        f.flush()
        os.fsync(f.fileno())
    pending.replace(path)


def interpret(text, finish, role):
    if finish == "length":
        return "length_truncated", None
    if finish != "stop":
        return "finish_invalid", None
    if not isinstance(text, str) or not text.strip():
        return "empty_content", None
    if role == "speaker":
        return "ok", text.strip()
    try:
        obj = json.loads(text)
    except ValueError:
        return "schema_invalid", None
    if not isinstance(obj, dict) or not isinstance(obj.get("reply"), str) or not obj["reply"].strip():
        return "schema_invalid", None
    if type(obj.get("opinion")) is not int or obj["opinion"] not in range(-2, 3):
        return "label_invalid", None
    return "ok", obj


def request(client, model, role, prompt, record):
    if model != MODEL:
        raise ValueError("仅允许 qwen4-max")
    options = {"response_format": {"type": "json_object"}} if role == "receiver" else {}
    start = time.monotonic()
    try:
        answer = client.chat.completions.create(model=MODEL, temperature=0.7, stream=False,
            max_tokens=LIMIT, extra_body={"enable_thinking": False},
            messages=[{"role": "user", "content": prompt}], **options)
        choice = answer.choices[0]
        usage = answer.usage
        record.update(model=answer.model, response_id=answer.id, raw_text=choice.message.content,
                      finish_reason=choice.finish_reason, input_tokens=getattr(usage,"prompt_tokens",None),
                      output_tokens=getattr(usage,"completion_tokens",None),
                      reasoning_tokens=getattr(getattr(usage,"completion_tokens_details",None),"reasoning_tokens",None))
        if answer.model != MODEL:
            return "model_mismatch", None
        if any(type(record[k]) is not int or record[k] < 0 for k in FIELDS[:2]):
            return "usage_unknown", None
        return interpret(record["raw_text"], choice.finish_reason, role)
    except Exception as exc:
        record.update(error_type=type(exc).__name__, http_status=getattr(exc,"status_code",None))
        return "transport_error", None
    finally:
        record["seconds"] = round(time.monotonic() - start, 3)


def run_once(client, root, count, steps, seed, budget, retries=0):
    agents = [dict(agent_id=chr(65+i), persona=p, initial_opinion=v) for i,(p,v) in enumerate(ROSTER[:count])]
    rid = "real_" + uuid.uuid4().hex
    path = root / rid / "run.json"
    path.parent.mkdir(parents=True, exist_ok=False)
    run = dict(run_id=rid, kind="real_llm", provider="百炼北京", model=MODEL, temperature=0.7,
               scenario=TOPIC, prompt_version="campus-v2", memory="最近两条有效个人互动",
               interaction_rule="每步均匀抽取两个不同角色", enable_thinking=False, response_format="json_object",
               max_output_tokens_per_request=LIMIT, agents=agents, steps=steps, seed=seed,
               max_retries=retries, started=now(), complete=False, flow_finished=False, eligible=False,
               budget_cap=budget, billing_status="待控制台核账", requests=[], calls=0, retries=0)
    data = dict(runs=[run], states=[], events=[])
    memory = {a["agent_id"]: [] for a in agents}
    opinions = {a["agent_id"]: a["initial_opinion"] for a in agents}
    rng = random.Random(seed)

    def snapshot(t, receiver=None):
        for a in agents:
            ident = a["agent_id"]
            observed = ident == receiver
            status = ("updated" if opinions[ident] is not None else "missing") if observed else "carried_forward"
            source = ("model_self_report" if status=="updated" else "parse_failed") if observed else status
            data["states"].append(dict(run_id=rid, time_step=t, agent_id=ident, initial_opinion=a["initial_opinion"],
                opinion=opinions[ident], status=status if t else "initial", source=source if t else "configured_initial"))

    def ask(t, role, prompt):
        for attempt in range(retries + 1):
            spent = sum(q["input_tokens"]+q["output_tokens"] for q in run["requests"])
            # Conservative byte bound plus chat framing and completion cap.
            if spent + len(prompt.encode("utf8")) + 512 + LIMIT > budget:
                return "budget_stop", None
            q = dict(time_step=t, role=role, attempt=attempt+1, status="in_flight",
                     input_tokens=None, output_tokens=None, reasoning_tokens=None, started=now())
            run["requests"].append(q)
            run["calls"] += 1
            run["retries"] += int(attempt>0)
            save(path,data)
            status, value = request(client, run["model"], role, prompt, q)
            q["status"] = status
            save(path,data)
            if status not in ("length_truncated","empty_content","schema_invalid","label_invalid"):
                break
        return status, value

    snapshot(0)
    save(path,data)
    start = time.monotonic()
    for t in range(1,steps+1):
        speaker, receiver = rng.sample(agents,2)
        x,y = speaker["agent_id"],receiver["agent_id"]
        def context(agent):
            ident = agent["agent_id"]
            return (f"{TOPIC} 你是{agent['persona']}，初始态度{agent['initial_opinion']}，最近态度{opinions[ident]}。"
                    f"态度从-2强烈反对到+2强烈支持。最近有效互动：{memory[ident][-2:]}。")
        status, msg = ask(t,"speaker",context(speaker)+"用一句话给同学发言，最多45个汉字。")
        event = dict(run_id=rid,event_id=f"{rid}-{t}",time_step=t,speaker=x,receiver=y,
                     before=opinions[y],after=opinions[y],message=msg or "",reply="",label_source="未接收",
                     valid=False, error=None)
        delivered = status == "ok"
        if delivered:
            status, decoded = ask(t,"receiver",context(receiver)+f"同学说：{msg}。以 JSON 输出 opinion 整数在-2到2，再给 reply 非空短句，限45字。")
            last = run["requests"][-1]
            event["reply"] = (last.get("raw_text") or "") if last["role"]=="receiver" and last["time_step"]==t else ""
            opinions[y] = decoded["opinion"] if status=="ok" else None
            event.update(after=opinions[y], label_source="model_self_report" if status=="ok" else "parse_failed")
            if status=="ok":
                memory[x].append(("发言",msg))
                memory[y].append(("接收",msg,decoded["reply"]))
        event.update(valid=status=="ok",error=None if status=="ok" else status)
        data["events"].append(event)
        snapshot(t,y if delivered else None)
        save(path,data)
        if not event["valid"]:
            break
    run["complete"] = len(data["events"])==steps and all(e["valid"] for e in data["events"])
    run.update(flow_finished=True,eligible=run["complete"],ended=now(),elapsed_seconds=round(time.monotonic()-start,3))
    for field in FIELDS:
        values = [q.get(field) for q in run["requests"]]
        run[field] = sum(values) if all(v is not None for v in values) else None
    save(path,data)
    print(path, "质量合格" if run["eligible"] else "已停止，请核账并检查失败事件", flush=True)
    return data


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model",choices=[MODEL],default=MODEL)
    parser.add_argument("--bailian-pilot",action="store_true")
    parser.add_argument("--steps",type=int,choices=[2],default=2)
    parser.add_argument("--seed",type=int,default=1)
    parser.add_argument("--experiment",action="store_true",help="质量通过后执行冻结的小批次")
    args = parser.parse_args()
    if not sys.stdin.isatty():
        raise SystemExit("请在本机交互式终端核对额度。")
    print("北京 qwen4-max：请确认同一业务空间、Key、有效期内余额和已生效的免费额度用完即停。")
    balance = int(input("确认后输入当前剩余 token 的保守整数下界（不确定请输入 0）："))
    available = min(balance, 998838) - 10000
    if available < 6000:
        raise SystemExit("余额未知或不足以保留缓冲，停止。")
    key = getpass.getpass("北京百炼 API Key（隐藏）：").strip()
    if not key:
        raise SystemExit("密钥为空。")
    client = OpenAI(api_key=key,base_url=ENDPOINT,max_retries=0,timeout=60)
    root = Path("results")
    root.mkdir(exist_ok=True)
    lock = root / "v2-active.lock"
    with lock.open("x") as f:
        f.write(now())
    try:
        plan = root / ("batch_"+uuid.uuid4().hex+".json")
        ledger = dict(checked=now(),quota_lower_bound=balance,source="本地操作者确认",reserve=10000,
                      provider_bill=None,baseline_tokens=1162,run_ids=[],phase="质量试验",pilot_estimate=1162)
        save(plan,ledger)
        trial = run_once(client,root,3,2,args.seed,6000)
        r = trial["runs"][0]
        ledger["run_ids"].append(r["run_id"])
        save(plan,ledger)
        if not args.experiment or not r["eligible"]:
            return
        from analysis import validate
        validate(trial)
        unit = (r["input_tokens"]+r["output_tokens"])/2
        available -= r["input_tokens"]+r["output_tokens"]
        # Two batches; the second estimate also uses observed formal runs.
        for seeds in ([101,102],[103,104]):
            estimate = round(unit*20*len(seeds))
            cap = max(6000, int(unit*20*2.5))
            ledger.update(phase="冻结配置：6人20步",seeds=[101,102,103,104])
            ledger.setdefault("batches",[]).append(dict(seeds=seeds,estimate=estimate,per_run_cap=cap,available=available))
            save(plan,ledger)
            if cap*len(seeds)>available:
                return
            for seed in seeds:
                sample = run_once(client,root,6,20,seed,cap)
                r = sample["runs"][0]
                ledger["run_ids"].append(r["run_id"])
                save(plan,ledger)
                if not r["eligible"]:
                    return
                validate(sample)
                used = r["input_tokens"]+r["output_tokens"]
                available -= used
                unit = max(unit,used/20)
    finally:
        lock.unlink()


if __name__ == "__main__":
    main()
