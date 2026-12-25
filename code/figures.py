"""figures.py - 논문의 그림 4.1, 4.2, 5.1, 5.2.  실행: python code/figures.py  (결과: figures/)"""
import os
import numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt, matplotlib.dates as md, matplotlib.font_manager as fm
H=os.path.join(os.path.dirname(os.path.abspath(__file__)),'..'); OUT=os.path.join(H,'figures'); os.makedirs(OUT,exist_ok=True); T=pd.Timestamp
F=[f for f in ('Noto Sans CJK KR','NanumGothic','Malgun Gothic','AppleGothic') if f in {x.name for x in fm.fontManager.ttflist}]
plt.rcParams.update({'font.family':F[:1] or ['sans-serif'],'axes.unicode_minus':False,'font.size':8.5,'axes.labelsize':9.5,'axes.titlesize':9.5,'xtick.labelsize':8,'ytick.labelsize':8,'axes.spines.top':False,'axes.spines.right':False,'legend.frameon':False,'savefig.dpi':300,'savefig.bbox':'tight'})
if not F: print('한글 글꼴이 없습니다. 나눔고딕 등을 설치하세요.')
s=pd.read_csv(f'{H}/data/ch4/supply_5coins.csv',header=[0,1],index_col=0); s.index=pd.to_datetime(s.index)
q=pd.DataFrame({'T':s[('USDT','qty')],'C':s[('USDC','qty')]})['2020-07-01':]; sh=100*q['T']/(q['T']+q['C']); w=(q['2023-03-01':'2023-04-05']-q.loc['2023-03-09'])/1e8
a=pd.read_csv(f'{H}/data/ch5/parallel_ARS.csv',parse_dates=['date']).set_index('date')
d=pd.read_csv(f'{H}/data/ch5/daily_centralbank.csv',parse_dates=['date'])
E6=[('아르헨티나 대폭 절하','ARS','2023-12-13'),('아르헨티나 cepo 해제','ARS','2025-04-14'),('나이지리아 환율 단일화','NGN','2023-06-14'),('우크라이나 고정환율 조정','UAH','2022-07-21'),('우크라이나 관리변동 전환','UAH','2023-10-03'),('볼리비아 고정환율 폐지','BOB','2026-06-29')]
G={}
for n,cu,dt in E6:
    x=d[d.currency==cu].set_index('date').premium_pct; x=pd.Series(x.values,(x.index-T(dt)).days); G[n]=x[(x.index>=-30)&(x.index<=30)]
CT,CC_,GR='#0f7a63','#2f62b5','#5f6672'
fig,ax=plt.subplots(figsize=(6.2,2.9)); ax.plot(sh.index,sh,color=CT,lw=1.6)
for x,l in (('2022-05-09','Terra 붕괴'),('2023-03-10','SVB 파산'),('2024-12-30','MiCA 전면 시행')):
    ax.axvline(T(x),color=GR,lw=.8,ls=(0,(3,3)),ymax=.88); ax.text(T(x),97.2,l,ha='center',va='center',fontsize=8.5)
ax.set_ylim(48,99); ax.set_yticks([50,60,70,80,90]); ax.set_ylabel('USDT 점유율(%)'); ax.xaxis.set_major_locator(md.YearLocator()); ax.xaxis.set_major_formatter(md.DateFormatter('%Y')); ax.grid(axis='y',color='#e6e6e6',lw=.6); ax.set_axisbelow(True)
ax.set_xlim(T('2020-05-15'),T('2027-02-10')); fig.savefig(os.path.join(OUT,'fig4_1.png')); plt.close(fig)
fig,ax=plt.subplots(figsize=(6.2,2.9)); ww=w['2023-03-01':'2023-03-31']
ax.axvspan(T('2023-03-10'),T('2023-03-13'),color='#e3e3e3',lw=0); ax.text(T('2023-03-11 12:00'),108,'USDC 디페그',ha='center',va='center',fontsize=8.5); ax.axhline(0,color=GR,lw=.8)
ax.plot(ww.index,ww['T'],color=CT,lw=1.8,marker='o',ms=3); ax.plot(ww.index,ww['C'],color=CC_,lw=1.8,marker='s',ms=3,ls=(0,(5,2)))
ax.text(T('2023-03-31 14:00'),ww['T'].iloc[-1],'USDT\n+%.0f'%ww['T'].iloc[-1],color=CT,va='center'); ax.text(T('2023-03-31 14:00'),ww['C'].iloc[-1],'USDC\n−%.0f'%-ww['C'].iloc[-1],color=CC_,va='center')
ax.set_ylim(-125,120); ax.set_yticks([-100,-50,0,50,100]); ax.set_yticklabels(['−100','−50','0','+50','+100']); ax.set_ylabel('3월 9일 대비 변화(억 달러)'); ax.set_xlim(T('2023-02-28 12:00'),T('2023-04-03 12:00')); ax.set_xticks([T('2023-03-%02d'%i) for i in (1,9,13,17,24,31)]); ax.xaxis.set_major_formatter(md.DateFormatter('3/%-d')); ax.set_xlabel('2023년')
fig.savefig(os.path.join(OUT,'fig4_2.png')); plt.close(fig)
fig,ax=plt.subplots(figsize=(6.2,3.2)); ax.axvspan(a.index[0],T('2025-04-13'),color='#efefef',lw=0)
ax.plot(a.index,a.official,color=GR,lw=1.5,ls=(0,(5,2)),label='공식환율'); ax.plot(a.index,a.par,color='#d08a1d',lw=2.6,alpha=.75,label='병행환율(blue)'); ax.plot(a.index,a.close,color=CT,lw=1.1,label='USDT 시세')
ax.set_ylim(0,2000); ax.set_yticks([0,500,1000,1500,2000]); ax.set_ylabel('1달러당 페소'); ax.set_xlim(T('2023-04-10'),T('2027-01-10')); ax.xaxis.set_major_locator(md.MonthLocator((1,7))); ax.xaxis.set_major_formatter(md.DateFormatter('%Y-%m'))
ax.text(T('2024-04-20'),1900,'자본통제(cepo) 기간',ha='center',va='center',fontsize=8.5); ax.legend(loc='lower right',fontsize=8.5); ax.annotate('대폭 절하(2023-12-13)',(T('2023-12-15'),560),(T('2024-02-10'),330),ha='left',va='center',fontsize=8.5,arrowprops=dict(arrowstyle='-',color=GR,lw=.8))
fig.savefig(os.path.join(OUT,'fig5_2.png')); plt.close(fig)
fig,axs=plt.subplots(2,3,figsize=(6.4,3.9),sharex=True,layout='constrained')
TOP=[200,45,95,45,30,60]
for ax,(n,cu,dt),top in zip(axs.flat,E6,TOP):
    x=G[n]; ax.axvline(0,color=GR,lw=.8,ls=(0,(3,3))); ax.axhline(0,color='#bdbdbd',lw=.7); ax.plot(x.index,x,color=CT,lw=1.3)
    for m in (x[x.index<0],x[x.index>0]): ax.plot([m.index.min(),m.index.max()],[m.mean()]*2,color='#c2561a',lw=1.6,ls=(0,(4,1.5)))
    c,e=n.split(' ',1); ax.set_title(f'{c}\n{e}({dt[:7]})',fontsize=9.5); ax.set_ylim(min(-3,x.min()*1.15)-top*.03,max(top,x.max()*1.08)); ax.set_xticks([-30,-15,0,15,30]); ax.set_xticklabels(['−30','−15','0','15','30'])
fig.supylabel('공식환율 대비 USDT 프리미엄(%)',fontsize=9.5); fig.supxlabel('사건일 기준 일수',fontsize=9.5)
fig.savefig(os.path.join(OUT,'fig5_1.png')); plt.close(fig)
