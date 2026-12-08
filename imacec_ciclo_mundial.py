from pathlib import Path
import pandas as pd
import numpy as np
import statsmodels.api as sm
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
P=Path(__file__).resolve().parent
# Previous monthly input, retrieved from BDE/INE and IMF PCTOT via DBnomics.
# World Bank WDI NY.GDP.MKTP.KD.ZG (World), snapshot 2026-08-09 via
# https://groundfact.com/world/indicators/gdp_growth (published precision).
world=pd.Series([3.586,3.997,2.781,3.579,4.567,2.03,2.319,3.074,4.495,4.059,4.489,4.431,2.092,-1.333,4.521,3.314,2.747,2.89,3.168,3.127,2.79,3.447,3.287,2.68,-2.886,6.485,3.44,2.859,2.9,2.921],index=range(1996,2026),name='pib_mundial_crecimiento_pct')
x=pd.read_csv(P/'imacec_commodities_series.csv',parse_dates=['mes']).set_index('mes')
assert x.index.is_unique and x.index.equals(pd.date_range(x.index.min(),x.index.max(),freq='MS',name='mes'))
cols=['imacec_pc','no_minero_pc','ctot']
a=x[cols].groupby(x.index.year).mean().where(x[cols].groupby(x.index.year).count().eq(12)); a.index.name='anio'
a=a.join(world)
a['world_log']=np.log1p(a.pib_mundial_crecimiento_pct/100)
a['ctot_log']=np.log(a.ctot).diff(); a['ctot_lag1']=a.ctot_log.shift(1); a['trend']=(a.index-1998)/10
# Fixed neutral reference, not zero world growth. Center around 1998-2019 mean log growth.
base=a.loc[1998:2019,'world_log'].mean(); a['world_dev']=a.world_log-base
print('baseline world GDP growth %',100*np.expm1(base))
def cagr(s):
    r=s.rolling(4,min_periods=4).mean(); return 100*np.expm1(np.log(r/r.shift(4))/4)
models={}
for n in ['imacec','no_minero']:
    pc=a[n+'_pc']; g=np.log(pc).diff(); a[n+'_observado_4a']=cagr(pc)
    reg=a[['ctot_log','ctot_lag1','world_dev','trend']].assign(g=g).dropna()
    train=reg.loc[~reg.index.isin([2020,2021])]
    assert len(train)==25 and train.index.max()==2024
    for spec, vv in [('commodities',['ctot_log','ctot_lag1','trend']),('mundial',['ctot_log','ctot_lag1','world_dev','trend'])]:
        m=sm.OLS(train.g,sm.add_constant(train[vv])).fit(cov_type='HAC',cov_kwds={'maxlags':1})
        use=[v for v in vv if v!='trend']; contribution=reg[use]@m.params[use]
        # Anchor 1997 level, no adjustment prior to first identified annual growth rate.
        adj=pc.loc[1997:2024]*np.exp(-contribution.reindex(range(1997,2025),fill_value=0).cumsum())
        a[n+'_'+spec+'_pc']=adj; a[n+'_'+spec+'_4a']=cagr(adj)
        models[n,spec]=m
        print(n,spec,'N',m.nobs,'R2',m.rsquared,'coef',m.params.round(4).to_dict(),'p',m.pvalues.round(3).to_dict())
    # Sensitivity: include pandemic observations and same variables; alternative exclude trend.
    for spec,t,vv in [('incl_pandemia',reg,['ctot_log','ctot_lag1','world_dev','trend']),('sin_tendencia',train,['ctot_log','ctot_lag1','world_dev'])]:
        m=sm.OLS(t.g,sm.add_constant(t[vv])).fit(cov_type='HAC',cov_kwds={'maxlags':1})
        use=[v for v in vv if v!='trend']; contribution=reg[use]@m.params[use]
        adj=pc.loc[1997:2024]*np.exp(-contribution.reindex(range(1997,2025),fill_value=0).cumsum())
        a[n+'_'+spec+'_4a']=cagr(adj)
        print(n,spec,'world beta',round(m.params['world_dev'],3))
print(a.filter(regex='4a$').loc[[2004,2008,2013,2017,2019,2023,2024,2025]].round(2).to_string())
a.to_csv(P/'imacec_ciclo_mundial_series.csv')
# Show continuous observed monthly series and annual fitted points (not monthly interpolations).
plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False})
fig,axs=plt.subplots(2,1,figsize=(13,9.4),sharex=True,sharey=True)
fig.subplots_adjust(left=.09,right=.96,top=.765,bottom=.15,hspace=.25)
fig.text(.09,.955,'Chile: crecimiento económico por habitante',fontsize=24,weight='bold')
fig.text(.09,.912,'Descontando el ciclo de commodities y la actividad económica mundial',fontsize=16)
fig.text(.09,.875,'Últimos 48 meses vs. 48 anteriores, anualizado | Ajustes estimados en años completos',fontsize=11,color='#475569')
dates=pd.to_datetime(a.index.astype(str)+'-12-01')
for ax,n,title in zip(axs,['imacec','no_minero'],['IMACEC total','IMACEC no minero']):
    ax.plot(x.index,x[n+'_observado_4a'],color='#54647B',lw=2.1,label='Observado (mensual)')
    ax.plot(dates,a[n+'_commodities_4a'],color='#DB8B25',lw=1.9,marker='o',ms=3.7,label='Ajustado por commodities (anual)')
    ax.plot(dates,a[n+'_mundial_4a'],color='#007F73',lw=2.5,marker='o',ms=4.2,label='Ajustado por commodities + PIB mundial (anual)')
    ax.axhline(0,color='#8190A1',lw=.9); ax.yaxis.set_major_locator(MultipleLocator(1)); ax.grid(axis='y',alpha=.2)
    ax.set_title(title,loc='left',weight='bold',fontsize=14,pad=10); ax.set_ylabel('Crecimiento (%)'); ax.set_xlim(pd.Timestamp('2003-09-01'),pd.Timestamp('2026-12-01'))
    ax.axvspan(pd.Timestamp('2025-01-01'),pd.Timestamp('2026-12-01'),color='#94A3B8',alpha=.11)
    ax.text(pd.Timestamp('2025-02-01'),.94,'Sin ajuste\nconjunto',transform=ax.get_xaxis_transform(),va='top',fontsize=9,color='#64748B')
handles,labels=axs[0].get_legend_handles_labels(); fig.legend(handles,labels,loc='upper left',bbox_to_anchor=(.085,.848),ncol=3,frameon=False,fontsize=10,columnspacing=1.5)
fig.text(.09,.088,'Fuentes: BCCh, INE, FMI PCTOT (serie previa) y Banco Mundial WDI (PIB mundial real, vía Groundfact).',fontsize=9,color='#475569')
fig.text(.09,.061,f'Referencia mundial: {100*np.expm1(base):.2f}% anual (1998–2019). OLS anual con rezago de commodities y tendencia; 2020–2021 fuera del ajuste de coeficientes.',fontsize=9,color='#475569')
fig.text(.09,.034,'Ajuste estadístico, no causal. Observaciones de Chile hasta sep. 2026; estimación conjunta hasta dic. 2024. Sin interpolación del PIB mundial.',fontsize=9,color='#475569')
fig.savefig(P/'imacec_ciclo_mundial.png',dpi=180,facecolor='white'); plt.close(fig)
