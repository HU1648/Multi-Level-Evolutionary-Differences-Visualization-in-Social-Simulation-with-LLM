import json
from pathlib import Path
import pandas as pd
import streamlit as st
from analysis import compare, comparable, macro, validate, windows

st.set_page_config(page_title="多层次演化差异分析",layout="wide")
st.title("多层次演化差异分析")
paths = sorted(Path("results").glob("real_*/run.json"))
sources = {"合成 · 已知差异":Path("data/demo.json"), **{p.parent.name:p for p in paths}}
uploaded = st.file_uploader("导入运行 JSON",type="json",accept_multiple_files=True)
selected = st.multiselect("本地数据",sources,default=[] if uploaded else ["合成 · 已知差异"])
try:
    data = {"runs":[],"states":[],"events":[]}
    parts = [json.loads(sources[key].read_text(encoding="utf8")) for key in selected]
    parts.extend(json.loads(f.getvalue()) for f in uploaded)
    if not parts:
        st.info("请选择或导入至少一次运行。")
        st.stop()
    for part in parts:
        for key in data:
            data[key].extend(part[key])
    states,events = validate(data)
except (ValueError,TypeError,KeyError,AttributeError,IndexError) as exc:
    st.error(f"数据校验失败：{exc}")
    st.stop()

runs = data["runs"]
quality = states.attrs["quality"]
st.dataframe([{"运行":r["run_id"],"来源":r["kind"],"版本":r.get("prompt_version","合成样例"),
               "质量":quality[r["run_id"]],"种子":r.get("seed")} for r in runs],hide_index=True)
m = macro(states)
st.header("群体轨迹")
for col,(field,label) in zip(st.columns(3),[("support","支持比例"),("mean","平均观点"),("coverage","有效观点覆盖率")]):
    col.write(label)
    col.line_chart(m.pivot(index="time_step",columns="run_id",values=field))
st.caption("支持指 +1 或 +2。分母为该步有标签的人数；有效人数变化时请结合覆盖率解读。")
st.dataframe(m,hide_index=True)
ids = list(quality)
pair = None
span = None
if len(ids)>=2:
    st.header("选择可比运行对")
    pairs = compare(states,runs)
    if pairs.empty:
        st.info("当前没有通过同配置、同步时间和全覆盖检查的运行对。")
    else:
        ordering = st.radio("候选顺序",["宏近 · 微远","宏近 · 微近","宏远"],horizontal=True)
        pairs = pairs.sort_values(["macro_distance","agent_state_distance"],
                                  ascending=[ordering!="宏远",ordering=="宏近 · 微近"])
        st.dataframe(pairs,hide_index=True)
        pair = st.selectbox("运行对",list(zip(pairs.run_a,pairs.run_b)),format_func=lambda p:" / ".join(p))
        ids = list(pair)
        length = st.number_input("窗口长度（状态时间点数）",1,int(m[m.run_id==ids[0]].time_step.max())+1,2)
        rank = st.radio("窗口排序",["宏观分歧","个体变化差","个体状态差"],horizontal=True)
        field = {"宏观分歧":"macro","个体变化差":"change","个体状态差":"micro"}[rank]
        table = windows(states,runs,*ids,length=int(length)).sort_values([field,"start"],ascending=[False,True])
        st.dataframe(table,hide_index=True)
        span = st.selectbox("联动候选窗口",[None,*zip(table.start,table.end)],
                            format_func=lambda w:"手动选择" if w is None else f"第 {w[0]} 至 {w[1]} 步")
    with st.expander("运行对资格依据"):
        from itertools import combinations
        for a,b in combinations(quality,2):
            st.write(a,b,"配置匹配" if comparable(runs,a,b) else "配置不匹配",quality[a],quality[b])
detail = states[states.run_id.isin(ids)].sort_values(["run_id","agent_id","time_step"]).copy()
detail["delta"] = detail.groupby(["run_id","agent_id"]).opinion.diff()
hi = int(detail.time_step.max())
if span is None:
    span = st.slider("时间范围",0,hi,(0,hi)) if hi else (0,0)
st.header("个体状态与交互")
agent = st.selectbox("角色",["全部",*sorted(detail.agent_id.unique())])
ss = detail[detail.time_step.between(*span)]
ee = events[events.run_id.isin(ids) & events.time_step.between(*span)]
if agent!="全部":
    ss = ss[ss.agent_id==agent]
    ee = ee[(ee.speaker==agent)|(ee.receiver==agent)]
rows=[]
for (rid,ident),g in ss.groupby(["run_id","agent_id"]):
    interactions = ee[ee.run_id==rid]
    sent = interactions[interactions.speaker==ident]
    received = interactions[interactions.receiver==ident]
    changed = g[g.delta.notna() & g.delta.ne(0)]
    rows.append(dict(运行=rid,角色=ident,发言=len(sent),接收=len(received),接触=len(sent)+len(received),
                     上升=int((g.delta>0).sum()),下降=int((g.delta<0).sum()),
                     变化步=changed.time_step.tolist()))
st.dataframe(rows,hide_index=True)
st.dataframe(ss,hide_index=True)
st.caption("配对由程序抽样。接收为 0 表示未被抽中接收；接收后是否改变需核对前后有效标签。")
st.dataframe(ee.groupby(["run_id","speaker","receiver"]).size().reset_index(name="次数"),hide_index=True)
if not ee.empty:
    chosen=st.selectbox("原始事件",ee.event_id.tolist())
    event=ee[ee.event_id==chosen].iloc[0]
    st.json({k:(None if pd.isna(v) else v) for k,v in event.to_dict().items()})
