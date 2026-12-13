"""Small, independent OpenAI-compatible simulation; not upstream reproduction."""
import argparse, datetime, json, os, random, time, uuid
import getpass
import sys
from pathlib import Path
from openai import OpenAI

def now(): return datetime.datetime.now(datetime.timezone.utc).isoformat()

def main():
    p=argparse.ArgumentParser(); p.add_argument('--model',required=True); p.add_argument('--seed',type=int,default=1); p.add_argument('--steps',type=int,default=2); p.add_argument('--temperature',type=float,default=0.7)
    p.add_argument('--bailian-pilot', action='store_true', help='北京百炼免费额度首轮，交互式输入密钥')
    args=p.parse_args()
    if args.bailian_pilot:
        if args.steps != 2 or not sys.stdin.isatty():
            raise SystemExit('请在交互式终端运行百炼首轮，步数为 2。')
        print(f'请核对北京地域 {args.model} 的免费额度余额、有效期和已生效的用完即停开关。')
        if input('已核对且额度充足时输入模型 Code 确认：').strip() != args.model:
            raise SystemExit('已取消。')
        key = getpass.getpass('百炼 API Key（输入隐藏，回车继续）：').strip()
        if not key:
            raise SystemExit('未输入密钥。')
        client = OpenAI(api_key=key, base_url='https://dashscope.aliyuncs.com/compatible-mode/v1',
                        max_retries=0, timeout=60)
    else:
        if not os.getenv('OPENAI_API_KEY'): raise SystemExit('缺少 OPENAI_API_KEY；没有发起模型请求。')
        client = OpenAI(max_retries=0)
    if not 1<=args.steps<=20: raise SystemExit('步骤必须在 1 到 20 之间')
    rng=random.Random(args.seed); rid='real_'+uuid.uuid4().hex
    agents=[dict(agent_id='A',persona='夜间学习的学生',initial_opinion=1),dict(agent_id='B',persona='关注预算的学生',initial_opinion=-1),dict(agent_id='C',persona='尚未决定的学生',initial_opinion=0)]
    run=dict(run_id=rid,kind='real_llm',scenario='虚构校园讨论是否延长图书馆开放时间',model=args.model,temperature=args.temperature,prompt_version='campus-v1',memory='每个角色的完整交互文本',interaction_rule='随机抽取两个不同角色，第一位发言第二位接收',steps=args.steps,seed=args.seed,agents=agents,started=now(),complete=False,calls=0,input_tokens=0,output_tokens=0,retries=0)
    d=dict(runs=[run],states=[],events=[]); opinions={a['agent_id']:a['initial_opinion'] for a in agents}; memories={a['agent_id']:[] for a in agents}
    for a in agents: d['states'].append(dict(run_id=rid,time_step=0,agent_id=a['agent_id'],initial_opinion=a['initial_opinion'],opinion=a['initial_opinion'],source='configured_initial',status='initial'))
    run['requests'] = []
    if args.bailian_pilot:
        run.update(provider='阿里云百炼（北京）', max_output_tokens_per_request=256, billing_status='待控制台核账')
    def call(prompt):
        run['calls']+=1
        record = dict(time_step=t, role='speaker' if run['calls'] % 2 else 'receiver',
                      input_tokens=None, output_tokens=None)
        run['requests'].append(record)
        started = time.monotonic()
        options = {'max_tokens': 256} if args.bailian_pilot else {}
        try:
            result=client.chat.completions.create(model=args.model,temperature=args.temperature,messages=[{'role':'user','content':prompt}], **options)
            if result.usage:
                record.update(input_tokens=result.usage.prompt_tokens, output_tokens=result.usage.completion_tokens)
            content = result.choices[0].message.content or ''
            record.update(raw_text=content, response_id=result.id, model=result.model,
                          finish_reason=result.choices[0].finish_reason)
            return content
        finally:
            record['seconds'] = round(time.monotonic()-started, 3)
            for field in ('input_tokens', 'output_tokens'):
                values = [item[field] for item in run['requests']]
                run[field] = sum(values) if None not in values else None
    start=time.monotonic(); out=Path('results')/rid; out.mkdir(parents=True,exist_ok=False)
    try:
        for t in range(1,args.steps+1):
            speaker,receiver=rng.sample(agents,2); x=speaker['agent_id']; y=receiver['agent_id']; before=opinions[y]
            context=lambda a: f"角色：{a['persona']}。初始态度：{a['initial_opinion']}。历史：{json.dumps(memories[a['agent_id']],ensure_ascii=False)}"
            msg=call(context(speaker)+'\n针对延长校园图书馆开放时间，简短发表观点。')
            reply=call(context(receiver)+'\n读到：'+msg+'\n请仅输出 JSON：{"reply":"简短回复","opinion":整数}，opinion 为 -2 到 2，表示你当前自报态度。')
            label=None; error=None
            try:
                parsed=json.loads(reply); value=parsed['opinion']
                if type(value) is not int or value not in [-2,-1,0,1,2]: raise ValueError('观点不在五级范围')
                label=value
            except (ValueError,KeyError,TypeError) as exc: error=str(exc)
            opinions[y]=label
            memories[x].append({'wrote':msg}); memories[y].append({'received':msg,'response':reply})
            d['events'].append(dict(event_id=f'{rid}-{t}',run_id=rid,time_step=t,speaker=x,receiver=y,before=before,after=label,message=msg,reply=reply,label_source='model_self_report' if label is not None else 'parse_failed',error=error,retries=0))
            for a in agents:
                ident=a['agent_id']; d['states'].append(dict(run_id=rid,time_step=t,agent_id=ident,initial_opinion=a['initial_opinion'],opinion=opinions[ident],source=('model_self_report' if label is not None else 'parse_failed') if ident==y else 'carried_forward',status=('updated' if label is not None else 'missing') if ident==y else 'carried_forward'))
        run['complete']=True
    except Exception as exc:
        run['failure']=type(exc).__name__ # Avoid recording potentially sensitive provider text.
    finally:
        run['ended']=now(); run['elapsed_seconds']=round(time.monotonic()-start,3)
        (out/'run.json').write_text(json.dumps(d,ensure_ascii=False,indent=2),encoding='utf-8')
        print('保存：',out/'run.json','完整：',run['complete'],'请求次数：',run['calls'])

if __name__=='__main__': main()
