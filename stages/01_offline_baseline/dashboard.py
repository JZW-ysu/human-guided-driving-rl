"""Read-only Streamlit dashboard: live logs, periodic evaluations and safe replay."""
from pathlib import Path
from datetime import datetime, timezone, timedelta
import time
import numpy as np
import pandas as pd
import streamlit as st
from src.data import ROOT, Scene
from src.dashboard_data import (scan_runs, read_json, catalog_signature, episode_options,
                                build_replay, playback_position)
from src.dashboard_charts import (COLORS, learning_curve, evaluation_curve,
                                  replay_scene, replay_curve)

st.set_page_config(page_title='INTERACTION 训练与回放',page_icon='🚗',layout='wide')
st.markdown('''<style>
.block-container{padding-top:1.6rem;padding-bottom:1.5rem;max-width:1800px}
h1{font-size:1.9rem!important}h2{font-size:1.2rem!important}h3{font-size:1.03rem!important}
[data-testid="stMetricValue"]{font-size:2rem}
[data-testid="stAlert"]{border-radius:8px}
</style>''',unsafe_allow_html=True)


@st.cache_resource
def get_scene():
    return Scene()


@st.cache_data(max_entries=16,show_spinner=False)
def get_replay(items,vehicle_id,versions):
    return build_replay(get_scene(),items,vehicle_id)


def pause():
    st.session_state.playing=False
    st.session_state.last_tick=time.monotonic()
    st.session_state.seek_generation=st.session_state.get('seek_generation',0)+1


def seek(slider_key):
    # Ignore callbacks from a prior playing/paused state, including those that
    # arrive after the final frame has already been reached.
    current_key=f"replay_slider_{st.session_state.get('seek_generation',0)}"
    if st.session_state.get('playing',False) or slider_key!=current_key:
        return
    target=int(st.session_state[slider_key])
    pause()
    st.session_state.frame=target


def change_frame(delta):
    pause()
    st.session_state.frame=max(0,min(st.session_state.replay_end,st.session_state.frame+delta))


def restart():
    pause()
    st.session_state.frame=0


def toggle_play():
    st.session_state.playing=not st.session_state.get('playing',False)
    st.session_state.last_tick=time.monotonic()
    st.session_state.seek_generation=st.session_state.get('seek_generation',0)+1


with st.sidebar:
    st.title('INTERACTION')
    st.caption('BC / CQL 离线学习实验室')
    page=st.radio('工作区',['训练与评估总览','车辆轨迹回放'],key='page')
    version=st.selectbox('项目版本',['第三版 · 连续加速度 CQL','第一版 · BC/CQL 基线','第二版 · 对照实验','自定义目录'],key='project_version')
    roots={
        '第三版 · 连续加速度 CQL':ROOT.parent/'03_next_stage/dashboard_results',
        '第一版 · BC/CQL 基线':ROOT/'results',
        '第二版 · 对照实验':ROOT.parent/'02_next_stage/results',
    }
    root_text=str(roots[version]) if version in roots else st.text_input('实验目录',str(ROOT/'results'))
    auto=st.checkbox('每 5 秒刷新结果',value=True)
    st.divider()
    if version.startswith('第三版'):
        st.caption('第三版 CQL：训练日志每 250 步；闭环验证每 1,000 步。回放使用验证集选定模型（6,000 / 7,000 步）。BC 初始化模型选于 30,000 步。')
    else:
        st.caption('第一版默认：训练日志每 500 步；开环验证每 5,000 步；新增闭环评估每 10,000 步。各实验以实际保存日志为准。')
    st.caption('只读查看：打开网页不会启动训练、更新权重或重算评估。')

results_root=Path(root_text).expanduser()
# Widget selections from another catalog must not leak into this one.
if st.session_state.get('results_root')!=str(results_root):
    for key in ('overview_runs','replay_runs','replay_vehicle','outcome_filter'):
        st.session_state.pop(key,None)
    st.session_state.results_root=str(results_root)
    pause()
initial_runs=scan_runs(results_root)
signature=catalog_signature(initial_runs)
st.session_state.catalog_signature=signature


@st.fragment(run_every=5 if auto else None)
def monitor():
    fresh=scan_runs(results_root)
    new=catalog_signature(fresh)
    if new!=st.session_state.catalog_signature:
        st.session_state.catalog_signature=new
        st.rerun()
    st.caption(f'刷新时间 {datetime.now(timezone(timedelta(hours=9))).strftime("%H:%M:%S")}（UTC+9） · '
               f'{len(fresh)} 次实验 · '+('每 5 秒自动读取新日志；回放进度保持' if auto else '自动刷新已关闭'))


def overview():
    st.title('训练与评估总览')
    st.caption('选择实验，查看学习过程与驾驶表现。训练完成不等于算法已收敛。')

    @st.fragment(run_every=5 if auto else None)
    def live_results():
        runs=scan_runs(results_root)
        if not runs:
            st.info('该目录暂时没有 BC 或 CQL 实验。新训练写出 config.json 后会自动出现。')
            return
        by_id={r['id']:r for r in runs}
        options=list(by_id)
        selected=st.multiselect('选择实验',options,default=options,format_func=lambda k:by_id[k]['name'],key='overview_runs')
        chosen=[by_id[k] for k in selected if k in by_id]
        stage3=any(r['config'].get('dashboard_stage')==3 for r in chosen)
        c1,c2,c3=st.columns([1,1,2])
        split=c1.selectbox('评估集合',['test','validation'],format_func=lambda x:'测试集（历史最终结果）' if x=='test' else '验证集（定期评估）',key='overview_split')
        smooth=c2.selectbox('曲线平滑',[1,5,10],format_func=lambda n:'原始记录' if n==1 else f'{n} 个记录点移动平均')
        diagnostic_labels={'q_mean':'CQL · Q 值','bellman':'CQL · Bellman 误差',
            'bc_loss':'BC · 训练损失','alpha':'CQL · 熵系数 α','actor_loss':'CQL · 策略损失',
            'td_mse':'CQL · TD 均方误差','cql_gap':'CQL · 保守项差值','supervised_mse':'CQL · 动作监督误差'}
        diagnostic=c3.selectbox('诊断指标',['actor_loss','td_mse','cql_gap','supervised_mse'] if stage3 else
            ['q_mean','bellman','bc_loss','alpha'],format_func=lambda s:diagnostic_labels[s])
        latest=[]
        for run in chosen:
            ev=[e for e in run['evaluations'] if e.split==split]
            if ev:
                latest.append((run,ev[-1],read_json(ev[-1].metrics_path)))
        cards=st.columns(3)
        for col,algo in zip(cards,['bc','cql']):
            vals=[m['success_rate'] for r,e,m in latest if r['config']['algorithm']==algo]
            col.metric(f'{algo.upper()} 所选实验平均到达率',f'{np.mean(vals):.1%}' if vals else '暂无评估')
            col.caption(f'{len(vals)} 次评估 · 各实验最新可用模型')
        cards[2].metric('所选实验',len(chosen))
        cards[2].caption('评估步数见下表；不同步数不视为公平算法比较。')
        left,right=st.columns(2)
        with left,st.container(border=True):
            if stage3:
                st.subheader('训练期间的闭环验证')
                metric=st.selectbox('验证曲线指标',['success_rate','collision_rate','timeout_rate'],
                    format_func=lambda s:{'success_rate':'到达率','collision_rate':'碰撞率','timeout_rate':'超时率'}[s])
                st.plotly_chart(evaluation_curve(chosen,'validation',metric),use_container_width=True,key='validation_plot')
                st.caption('星号为已保存并用于测试的选定模型；曲线上的其他步数只有历史指标，不能切换回放。')
            else:
                st.subheader('验证集速度预测误差')
                st.caption('MAE / m/s · 对数纵轴 · 按实际日志显示')
                st.plotly_chart(learning_curve(chosen,'target_speed_mae_mps','validation',smooth,True),use_container_width=True,key='validation_plot')
        with right,st.container(border=True):
            algo='bc' if diagnostic=='bc_loss' else 'cql'
            field='loss' if diagnostic=='bc_loss' else diagnostic
            st.subheader(diagnostic_labels[diagnostic])
            st.caption('第三版 CQL 每 250 步记录；损失变化需结合闭环结果判断。' if stage3 else '按实际保存的训练日志绘制')
            st.plotly_chart(learning_curve([r for r in chosen if r['config']['algorithm']==algo],field,
                            smooth=smooth,log=diagnostic=='bc_loss'),use_container_width=True,key='diagnostic_plot')
            if stage3:
                st.caption('前 5,000 步固定策略、更新价值网络；BC 初始化模型没有逐步训练损失日志，保留其已有验证记录。')
        st.subheader('逐次实验结果')
        states={'completed':'已完成','training':'训练中','evaluating':'评估中','evaluation_failed':'评估失败','unknown':'无运行状态记录'}
        table=[]
        for run in chosen:
            match=next(((ev,m) for r,ev,m in latest if r['id']==run['id']),None)
            row={'实验':run['name'],'算法':run['config']['algorithm'].upper(),'种子':run['config']['seed'],
                 '训练完成/已记录步数':run['step'],'状态':states.get(run['phase'],run['phase'])}
            if match:
                ev,m=match
                row.update({'评估模型步数':f'{ev.step:,}','到达率':f'{m["success_rate"]:.1%}',
                    '碰撞率':f'{m["collision_rate"]:.1%}','超时率':f'{m["timeout_rate"]:.1%}',
                    '平均回报':round(m['mean_return'],2)})
                if 'target_speed_mae_mps' in m:
                    row['速度 MAE (m/s)']=round(m['target_speed_mae_mps'],4)
                if stage3:
                    row['平均 |加速度| (m/s²)']=round(m['mean_abs_acc_mps2'],3)
                    row['平均 |加加速度| (m/s³)']=round(m['mean_abs_jerk_mps3'],3)
            else:
                row['评估模型步数']='等待该集合评估'
            table.append(row)
        st.dataframe(pd.DataFrame(table),use_container_width=True,hide_index=True)
        if stage3:
            st.caption('第三版输出加速度（m/s²）；平均回报沿用评估环境记分，不等于训练时的安全奖励。CQL 三个种子共享 BC 初始化模型。')
        for run in chosen:
            if run['evaluation_errors']:
                st.error(f'{run["name"]} 存在失败的评估，请查看对应 evaluations 目录中的 evaluation.log。')
        with st.expander('查看各评估步数的表现',expanded=False):
            metric=st.selectbox('评估指标',['success_rate','collision_rate','mean_return'],format_func=lambda x:{'success_rate':'到达率','collision_rate':'碰撞率','mean_return':'平均回报'}[x])
            st.plotly_chart(evaluation_curve(chosen,split,metric),use_container_width=True)
            st.caption('第三版验证曲线使用历史检查点指标，测试仅显示选定模型；旧实验缺失的中间评估不补造。')
        with st.expander('所选实验的训练配置'):
            for run in chosen:
                st.write(run['name']);st.json(run['config'],expanded=False)
    live_results()


def replay_page():
    st.title('车辆轨迹回放')
    st.caption('从已保存评估中选择实验、模型步数和车辆。发生碰撞时，整个对比回放立即暂停。')
    runs=[r for r in initial_runs if r['evaluations']]
    if not runs:
        st.info('还没有完整的评估轨迹。定期评估完成后会自动出现在这里。')
        return
    by_id={r['id']:r for r in runs}
    defaults=([r['id'] for r in runs if r['name']=='cql_seed1'] if version.startswith('第三版') else
              [r['id'] for r in runs if r['name'] in ('bc_seed0','cql_seed0')][:2]) or [runs[0]['id']]
    ids=st.multiselect('回放实验（最多两个）',list(by_id),default=defaults,
                       format_func=lambda k:by_id[k]['name'],max_selections=2,key='replay_runs')
    if not ids:
        st.info('请选择至少一个实验。');return
    split=st.selectbox('回放评估集合',['test','validation'],format_func=lambda s:'测试集' if s=='test' else '验证集',key='replay_split')
    items=[];chosen=[]
    for col,key in zip(st.columns(len(ids)),ids):
        run=by_id[key];ev=[e for e in run['evaluations'] if e.split==split]
        if not ev:
            col.info(f'{run["name"]} 暂无该集合的评估。');return
        selected=col.selectbox(f'{run["name"]} 的模型',ev,index=len(ev)-1,
            format_func=lambda e:e.label,key=f'model_{key}_{split}')
        items.append((run['name'],selected));chosen.append(run)
    tables=[episode_options(e) for _,e in items]
    common=set(tables[0].vehicle_id.astype(int))
    for table in tables[1:]:common &= set(table.vehicle_id.astype(int))
    c1,c2,c3=st.columns([1,2,1])
    outcome=c1.selectbox('筛选回放结果',['全部','包含碰撞','全部到达','包含超时'],key='outcome_filter')
    def accepted(vid):
        outcomes=[table.loc[table.vehicle_id==vid,'result'].iloc[0] for table in tables]
        return outcome=='全部' or outcome=='包含碰撞' and 'collision' in outcomes or outcome=='全部到达' and all(s=='success' for s in outcomes) or outcome=='包含超时' and 'time_exceed' in outcomes
    vehicles=sorted(v for v in common if accepted(v))
    if not vehicles:
        st.info('当前条件没有共同车辆。');return
    labels={'collision':'碰撞','success':'到达','time_exceed':'超时'}
    def vehicle_label(v):
        return f'车辆 {v} · '+' / '.join(labels[t.loc[t.vehicle_id==v,'result'].iloc[0]] for t in tables)
    vehicle=c2.selectbox('选择车辆',vehicles,format_func=vehicle_label,key='replay_vehicle')
    rate=c3.selectbox('回放速度',[0.5,1.,2.,4.],index=1,format_func=lambda x:f'{x:g} ×',key='replay_rate')
    show1,show2=st.columns(2)
    show_truth=show1.checkbox('显示真实轨迹',True)
    show_traffic=show2.checkbox('显示周围车辆',True)
    versions=tuple((e.traces_path.stat().st_mtime_ns,e.episodes_path.stat().st_mtime_ns) for _,e in items)
    with st.spinner('读取车辆轨迹…'):
        try:replay=get_replay(tuple(items),vehicle,versions)
        except (ValueError,OSError) as exc:
            st.error(f'无法回放：{exc}');return
    for model,run in zip(replay['models'],chosen):model['color']=COLORS[run['config']['algorithm']]
    if len(replay['models'])==2 and replay['models'][0]['color']==replay['models'][1]['color']:
        replay['models'][1]['color']='#8b5cf6'
    if all(r['config'].get('dashboard_stage')==3 for r in chosen):
        st.caption('第三版 · 中国合流场景 · 连续加速度控制；以下为冻结模型重新评估并核对结果后的逐帧记录。')
    identity=(tuple(e.key for _,e in items),vehicle,versions)
    if st.session_state.get('replay_identity')!=identity:
        st.session_state.replay_identity=identity
        st.session_state.frame=0;pause()
    st.session_state.replay_end=replay['end_step']
    if not st.session_state.get('playing',False):st.session_state.last_tick=time.monotonic()

    scheduled_playing=st.session_state.get('playing',False)
    @st.fragment(run_every=0.2 if scheduled_playing else None)
    def player():
        playing=st.session_state.get('playing',False)
        if scheduled_playing != playing:
            st.rerun()
        now=time.monotonic()
        if playing:
            delta=int((now-st.session_state.last_tick)*10*rate)
            frame,hit,done=playback_position(st.session_state.frame,delta,replay['end_step'],replay['collision_step'])
            st.session_state.frame=frame
            if delta:st.session_state.last_tick+=delta/(10*rate)
            if done:
                pause()
                # Stop this fragment's timer. All selection and collision state is retained.
                st.rerun()
        frame=st.session_state.frame
        # Keep a visible time axis; each playback/pause transition gets a new
        # key so delayed widget events cannot overwrite the authoritative frame.
        slider_key=f"replay_slider_{st.session_state.get('seek_generation',0)}"
        st.session_state[slider_key]=frame
        _,collision,ended=playback_position(frame,0,replay['end_step'],replay['collision_step'])
        if collision:
            hit=[m for m in replay['models'] if m['collision_step']==frame]
            names='、'.join(m['name'] for m in hit)
            partners='；'.join(f'{m["name"]} 与车辆 {m["collision_partner"]}' for m in hit if m['collision_partner'] is not None)
            st.error(f'碰撞！回放已自动暂停 · {frame/10:.1f} 秒 · 车辆 {vehicle} · {names}'+
                     (f'（{partners}）' if partners else '')+'。请向前拖动时间轴检查原因，或点击“从头回放”。',icon='🚨')
        elif ended:
            st.info('本次回放已结束。可以拖动时间轴检查任意时刻，或从头回放。')
        controls=st.columns([1,1,1,1,3])
        if controls[0].button('暂停' if st.session_state.get('playing') else '播放',disabled=ended,key='play_button',on_click=toggle_play):st.rerun()
        if controls[1].button('上一帧',on_click=change_frame,args=(-1,),key='previous_button'):st.rerun()
        if controls[2].button('下一帧',disabled=ended,on_click=change_frame,args=(1,),key='next_button'):st.rerun()
        if controls[3].button('从头回放',on_click=restart,key='restart_button'):st.rerun()
        controls[4].write(f'**{frame/10:.1f} / {replay["end_step"]/10:.1f} 秒** · 第 {frame} 帧 · '+('碰撞暂停' if collision else '播放中' if st.session_state.get('playing') else '已暂停'))
        st.slider('回放时间轴（帧；每帧 0.1 秒）',0,max(1,replay['end_step']),
                  key=slider_key,on_change=seek,args=(slider_key,),
                  disabled=st.session_state.get('playing',False))
        st.caption(f'轨迹时长 {replay["end_step"]/10:.1f} 秒 · 播放速度 {rate:g}× · '
                   f'连续播放约需 {replay["end_step"]/10/rate:.1f} 秒；暂停后可拖动时间轴。')
        left,right=st.columns([3,1])
        with left,st.container(border=True):
            st.subheader('轨迹与周围交通')
            st.plotly_chart(replay_scene(get_scene(),replay,frame,show_truth,show_traffic),use_container_width=True,key='replay_scene')
            st.caption('灰色细线为原始车辆轨迹，不是道路边界。两个算法分别评估，此处仅叠加对比。')
        with right,st.container(border=True):
            st.subheader('本车整段评估结果')
            for index,m in enumerate(replay['models']):
                ep=m['episode'];r=m['frames'].iloc[min(frame,len(m['frames'])-1)]
                st.write(f'**{m["name"]}** · {labels[ep["result"]]}')
                st.caption(f'{m["evaluation"].label} · 终止于 {int(ep["steps"])/10:.1f} 秒')
                st.write(f'累计回报 **{ep["return_sum"]:.2f}** · 平均位置误差 **{ep["ade_m"]:.2f} m**')
                st.write(f'所选时刻车速 **{r.speed:.2f} m/s**')
                if index<len(replay['models'])-1:st.divider()
        l,r=st.columns(2)
        with l:
            st.subheader('实际车速')
            st.plotly_chart(replay_curve(replay,frame,'speed'),use_container_width=True,key='speed_replay')
        with r:
            fields=['displacement_error','acceleration']
            if all('acceleration_command' in m['frames'] for m in replay['models']):
                fields.append('acceleration_command')
            field=st.selectbox('回放诊断曲线',fields,format_func=lambda s:{'displacement_error':'与真实位置的距离',
                'acceleration':'实际加速度','acceleration_command':'模型输出的加速度指令'}[s])
            st.plotly_chart(replay_curve(replay,frame,field),use_container_width=True,key='error_replay')
    player()


monitor()
if page=='训练与评估总览':
    pause()
    overview()
else:
    replay_page()
