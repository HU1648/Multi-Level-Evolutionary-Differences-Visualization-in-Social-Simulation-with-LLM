import json
from pathlib import Path
import pandas as pd
import streamlit as st
from analysis import validate, macro, compare, windows

st.set_page_config(page_title='多层次演化差异分析', layout='wide')
st.title('多层次演化差异分析原型')
st.caption('探索性比较；互动记录仅供追踪，不证明因果。')
uploads=st.file_uploader('导入一个或多个本项目 JSON，或使用合成示例',type='json',accept_multiple_files=True)
try:
    if uploads:
        data={'runs':[],'states':[],'events':[]}
        for upload in uploads:
            part=json.load(upload)
            for key in data: data[key].extend(part[key])
    else: data=json.loads(Path('data/demo.json').read_text(encoding='utf-8'))
    s,e=validate(data)
except Exception as exc:
    st.error(f'数据读取或校验失败：{exc}'); st.stop()
st.warning('数据来源：'+', '.join(f"{r['run_id']} = {r.get('kind','未标注')}" for r in data['runs']))
ids=sorted(s.run_id.unique()); selected=st.multiselect('选择运行（至少两次）',ids,default=ids[:2])
if len(selected)<2: st.info('请选择至少两次运行'); st.stop()
s=s[s.run_id.isin(selected)]; e=e[e.run_id.isin(selected)]; m=macro(s)
st.header('群体轨迹')
for field,label in [('support','支持比例'),('mean','平均观点')]:
    st.subheader(label); st.line_chart(m.pivot(index='time_step',columns='run_id',values=field))
st.caption('五级分布为各等级人数除以有效人数；缺失不视为中立。')
st.dataframe(m,hide_index=True)
st.header('运行对与候选差异区间')
st.caption('宏观距离：全时间步支持比例差和平均观点差/4 的等权平均；角色状态差为同 ID 绝对差/4 的平均。仅可比较相同角色设定。')
st.dataframe(compare(s,data['runs']),hide_index=True)
a,b=selected[:2]
try: st.dataframe(windows(s,data['runs'],a,b),hide_index=True)
except ValueError as exc: st.warning(str(exc))
lo,hi=int(s.time_step.min()),int(s.time_step.max())
span=st.slider('时间范围',lo,hi,(lo,hi)) if lo<hi else (lo,hi)
agent=st.selectbox('智能体', ['全部']+sorted(s.agent_id.unique()))
ss=s[s.time_step.between(*span)]; ee=e[e.time_step.between(*span)]
if agent!='全部': ss=ss[ss.agent_id==agent]; ee=ee[(ee.speaker==agent)|(ee.receiver==agent)]
st.header('个体状态与变化')
changes=ss.sort_values('time_step').copy()
changes['delta']=changes.groupby(['run_id','agent_id']).opinion.diff()
st.caption('变化按所选时间范围内相邻状态计算；范围首个状态不计变化。')
st.dataframe(changes.groupby(['run_id','agent_id'],as_index=False).agg(changes=('delta',lambda x:int((x.notna() & (x!=0)).sum()))),hide_index=True)
st.dataframe(ss.sort_values(['run_id','time_step','agent_id']),hide_index=True)
st.header('互动与原始证据')
st.caption('事件表展示发言者、接收者以及接收前后状态；未出现在接收者列与接收后未变化可以区分。')
st.dataframe(ee,hide_index=True)
if not ee.empty:
    chosen=st.selectbox('查看事件',ee.event_id.tolist()); row=ee[ee.event_id==chosen].iloc[0]
    st.write('消息：',row.message); st.write('回复：',row.reply); st.write('标签来源：',row.label_source)
