"""Plotly figures built entirely from recorded experiment data."""
import numpy as np
import plotly.graph_objects as go
from .simulator import rectangle_corners

COLORS={'bc':'#2875df','cql':'#d17a24','truth':'#287d65'}


def style(fig,height=300):
    fig.update_layout(template='plotly_white',height=height,margin=dict(l=45,r=15,t=25,b=45),
        font=dict(family='Microsoft YaHei, Segoe UI, sans-serif',size=12,color='#37445b'),
        legend=dict(orientation='h',y=1.12,x=0),hovermode='x unified',
        paper_bgcolor='rgba(0,0,0,0)',plot_bgcolor='rgba(0,0,0,0)')
    fig.update_xaxes(gridcolor='#e8edf4',zeroline=False)
    fig.update_yaxes(gridcolor='#e8edf4',zeroline=False)
    return fig


def learning_curve(runs,field,source='history',smooth=1,log=False):
    fig=go.Figure()
    for run in runs:
        df=run[source]
        if df.empty or field not in df:
            continue
        seed=int(run['config']['seed'])
        fig.add_trace(go.Scatter(x=df.step,y=df[field].rolling(smooth,min_periods=1).mean(),
            mode='lines',name=run['name'],line=dict(color=COLORS[run['config']['algorithm']],
            dash=['solid','dash','dot'][seed%3],width=2),hovertemplate='%{y:.5g}<extra>%{fullData.name}</extra>'))
    style(fig)
    fig.update_xaxes(title='训练步数')
    fig.update_yaxes(type='log' if log else 'linear')
    return fig


def evaluation_curve(runs,split,field):
    from .dashboard_data import read_json
    fig=go.Figure()
    for run in runs:
        if split=='validation' and run['config'].get('dashboard_stage')==3:
            df=run['validation']
            if not df.empty and field in df:
                color=COLORS['bc'] if run['config']['algorithm']=='bc' else ['#d17a24','#8b5cf6','#1d8d9a'][int(run['config']['seed'])%3]
                fig.add_trace(go.Scatter(x=df.step,y=df[field],mode='lines+markers',name=run['name'],line=dict(color=color)))
                selected=run['config']['selected_step']
                point=df[df.step==selected]
                if not point.empty:
                    fig.add_trace(go.Scatter(x=point.step,y=point[field],mode='markers',
                        marker=dict(symbol='star',size=14,color=color),showlegend=False,name=run['name']+' · 选定模型'))
            continue
        items=[e for e in run['evaluations'] if e.split==split]
        rows=[read_json(e.metrics_path) for e in items]
        if not rows:
            continue
        fig.add_trace(go.Scatter(x=[r['training_steps'] for r in rows],y=[r[field] for r in rows],
            mode='lines+markers',name=run['name'],line=dict(color=COLORS[run['config']['algorithm']],
            dash=['solid','dash','dot'][int(run['config']['seed'])%3]),
            hovertemplate='%{y:.3f}<extra>%{fullData.name}</extra>'))
    style(fig,270)
    if any(r['config'].get('dashboard_stage')==3 for r in runs):
        fig.update_layout(height=320,margin=dict(l=45,r=15,t=65,b=45),legend=dict(y=1.32))
    fig.update_xaxes(title='评估所用模型的训练步数')
    if field.endswith('_rate'):
        fig.update_yaxes(tickformat='.0%',range=[0,1])
    return fig


def replay_scene(scene,replay,step,show_truth=True,show_traffic=True):
    truth=replay['truth']; t=truth.iloc[min(step,len(truth)-1)]
    first=truth.iloc[0]; length,width=first.length,first.width
    fig=go.Figure()
    xmin,xmax=truth.x.min()-15,truth.x.max()+15
    ymin,ymax=truth.y.min()-17,truth.y.max()+17
    nearby=scene.df[scene.df.x.between(xmin,xmax)&scene.df.y.between(ymin,ymax)]
    xx=[];yy=[]
    for _,g in list(nearby.groupby('track_id'))[:60]:
        if len(g)>10:
            xx.extend(g.x.iloc[::8].tolist()+[None]);yy.extend(g.y.iloc[::8].tolist()+[None])
    fig.add_trace(go.Scatter(x=xx,y=yy,mode='lines',line=dict(color='rgba(150,165,183,.22)',width=.7),
                            hoverinfo='skip',showlegend=False))
    collision=replay['collision_step'] is not None and step>=replay['collision_step']
    partners={m['collision_partner'] for m in replay['models'] if m['collision_step']==step}
    def car(x,y,heading,l,w,fill,line,name,showlegend=False):
        p=rectangle_corners(x,y,heading,l,w);p=np.vstack([p,p[0]])
        fig.add_trace(go.Scatter(x=p[:,0],y=p[:,1],mode='lines',fill='toself',fillcolor=fill,
            line=dict(color=line,width=2),name=name,showlegend=showlegend,
            hovertemplate=name+'<extra></extra>'))
    if show_traffic:
        for other in scene.frames[int(t.timestamp_ms)]:
            if int(other[0])!=replay['vehicle_id'] and xmin<=other[1]<=xmax and ymin<=other[2]<=ymax:
                hit=collision and int(other[0]) in partners
                car(other[1],other[2],other[5],other[6],other[7],
                    '#f8b9ba' if hit else '#a9b4c3','#d62839' if hit else '#a9b4c3',f'周围车辆 {int(other[0])}')
    if show_truth:
        fig.add_trace(go.Scatter(x=truth.x,y=truth.y,mode='lines',name='真实轨迹',
                                line=dict(color=COLORS['truth'],dash='dash',width=2)))
        car(t.x,t.y,t.psi_rad,length,width,'rgba(0,0,0,0)',COLORS['truth'],'真实车辆位置')
    for index,model in enumerate(replay['models']):
        frames=model['frames'];end=min(step,len(frames)-1);r=frames.iloc[end]
        algo=model['evaluation'].run.lower().split('_')[0]
        # Custom run names need not contain the algorithm; store its color at loading.
        color=model.get('color',COLORS.get(algo,['#2875df','#d17a24'][index%2]))
        hit=model['collision_step'] is not None and step>=model['collision_step']
        fig.add_trace(go.Scatter(x=frames.x.iloc[:end+1],y=frames.y.iloc[:end+1],mode='lines',
            name=model['name'],line=dict(color=color,width=3)))
        car(r.x,r.y,r.heading,length,width,'#d62839' if hit else color,'#a50015' if hit else color,model['name'])
        fig.add_annotation(x=r.x,y=r.y,text=model['name'],showarrow=False,
                           yshift=22+index*18,font=dict(size=11,color='#a50015' if hit else color))
        if hit:
            fig.add_trace(go.Scatter(x=[r.x],y=[r.y],mode='markers',showlegend=False,
                marker=dict(symbol='circle-open',size=42,color='#d62839',line=dict(width=4)),hoverinfo='skip'))
    style(fig,390)
    fig.update_layout(hovermode='closest',legend=dict(y=1.1),uirevision=f'{replay["vehicle_id"]}-'+','.join(m['name'] for m in replay['models']))
    fig.update_xaxes(range=[xmin,xmax],title='场景 X / m')
    fig.update_yaxes(range=[ymin,ymax],title='场景 Y / m',scaleanchor='x',scaleratio=1)
    return fig


def replay_curve(replay,step,field):
    fig=go.Figure()
    for i,m in enumerate(replay['models']):
        df=m['frames']
        fig.add_trace(go.Scatter(x=df.step/10,y=df[field],mode='lines',name=m['name'],
            line=dict(color=m.get('color',['#2875df','#d17a24'][i%2]),width=2)))
    if field=='speed':
        truth=replay['truth']
        fig.add_trace(go.Scatter(x=np.arange(len(truth))/10,y=truth.speed,mode='lines',name='真实记录',
                                line=dict(color=COLORS['truth'],dash='dash')))
    fig.add_vline(x=step/10,line_dash='dot',line_color='#8995a8')
    style(fig,245)
    fig.update_xaxes(title='回放时间 / s')
    fig.update_yaxes(title={'speed':'m/s','acceleration':'m/s²','acceleration_command':'m/s²'}.get(field,'m'),rangemode='tozero')
    return fig
