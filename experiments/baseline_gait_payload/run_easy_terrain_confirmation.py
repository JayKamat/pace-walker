import time
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from pace.paths import PROCESSED
from pace.runs import finish_run,start_run
from pace.sim.arcrl import cpg_controller_class
from pace.sim.rollout import walk_terrain_grid,write_walks

LOADS=[0,.1,.2,.3,.4]
SEEDS=list(range(40,55))
SLOPES=[0.,2.]
ROUGHNESS=[0.,.005]
STEPS=[0.]
HEADINGS=[0]
WORKERS=4
MAX_STEPS=1000
PRESETS={
 'confirm_stock_f15_d60_a30':dict(freq=1.5,duty=.60,hip_amp_deg=30,knee_flex_deg=-60,ankle_lift_deg=80,front_push_deg=30),
 'confirm_phys_f15_d60_a30':dict(freq=1.5,duty=.60,hip_amp_deg=30,knee_flex_deg=-60,ankle_lift_deg=80,front_push_deg=30),
}
ROBOTS={'confirm_stock_f15_d60_a30':'leaper','confirm_phys_f15_d60_a30':'leaper_phys'}
cls=cpg_controller_class('leaper'); cls.PRESETS={**cls.PRESETS,**PRESETS}

def main():
 config={'stage':'confirmatory easy terrain baseline','terrain':{'slope_deg':SLOPES,'roughness_rms_m':ROUGHNESS,'step_m':STEPS,'heading_deg':HEADINGS,'roughness_width_m':.15},
         'loads_fraction_of_unloaded_body_mass':LOADS,'seeds':SEEDS,'presets':PRESETS,'robot_by_preset':ROBOTS,
         'max_control_steps':MAX_STEPS,'workers':WORKERS,'terrain_seed':11}
 run=start_run('baseline_easy_terrain_confirmatory',config,seeds=SEEDS)
 t0=time.perf_counter(); records=[]
 for robot in ['leaper','leaper_phys']:
  names=[name for name,model in ROBOTS.items() if model==robot]
  records.extend(walk_terrain_grid(SLOPES,ROUGHNESS,STEPS,HEADINGS,LOADS,names,SEEDS,MAX_STEPS,WORKERS,robot,'cpg',tile_seed=11))
 elapsed=time.perf_counter()-t0
 parts=write_walks(records,PROCESSED/'walks',part=run.name)
 df=pd.DataFrame([r.__dict__ for r in records])
 df['preset_name']=df.gait.str.extract(r'"preset":\s*"([^\"]+)"')
 df['robot']=df.preset_name.map(ROBOTS.get)
 df['slope_deg']=df.tile_id.str.extract(r'^s([^_]+)').astype(float)
 df['roughness_m']=df.tile_id.str.extract(r'_r([^_]+)').astype(float)
 df['fell']=df.fell.astype(bool); df['forward']=df.speed_mps>0
 df.to_csv(run/'records.csv',index=False)
 rows=[]
 group_cols=['preset_name','robot','slope_deg','roughness_m','load_frac']
 for key,g in df.groupby(group_cols,sort=False):
  preset,robot,slope,rough,load=key
  good=g[~g.fell]; n=len(good); mean=good.speed_mps.mean() if n else np.nan
  ci=stats.t.ppf(.975,n-1)*stats.sem(good.speed_mps) if n>1 else np.nan
  rows.append(dict(preset_name=preset,robot=robot,slope_deg=slope,roughness_m=rough,load_frac=load,
    n_total=len(g),n_upright=n,fall_rate=g.fell.mean(),forward_rate=g.forward.mean(),mean_upright_net_mps=mean,
    ci_low_mps=mean-ci,ci_high_mps=mean+ci))
 summary=pd.DataFrame(rows); summary.to_csv(run/'summary.csv',index=False)
 terrain_rows=[(0.,0.),(0.,.005),(2.,0.),(2.,.005)]
 terrain_labels=['flat, smooth','flat, 5 mm bumps','2° uphill, smooth','2° uphill, 5 mm bumps']
 colors=['#555555','#25865a','#2878b5','#d17922']
 fig,axs=plt.subplots(1,2,figsize=(12,5),sharey=True)
 for ax,(preset,robot) in zip(axs,ROBOTS.items()):
  sub=summary[summary.preset_name==preset]
  for (slope,rough),label,color in zip(terrain_rows,terrain_labels,colors):
   q=sub[(sub.slope_deg==slope)&(sub.roughness_m==rough)].sort_values('load_frac')
   ax.errorbar(q.load_frac*100,q.mean_upright_net_mps,yerr=[q.mean_upright_net_mps-q.ci_low_mps,q.ci_high_mps-q.mean_upright_net_mps],
     marker='o',capsize=2,label=label,color=color)
  ax.set_title(f'{robot}: 1.5 Hz, 60% stance, 30° hip swing'); ax.set_xlabel('Additional torso mass (% of unloaded body mass)'); ax.grid(alpha=.25)
 axs[0].set_ylabel('Mean net speed while upright (m/s)')
 axs[1].legend(fontsize=8)
 fig.suptitle('SIMULATION ONLY — confirmatory easy-terrain sweep (15 seeds per setting)\nError bars are 95% t intervals; negative net speed means backward movement',y=1.03)
 fig.tight_layout(); speed_plot=run/'terrain_speed_vs_load_confirmatory.png'; fig.savefig(speed_plot,dpi=180,bbox_inches='tight'); plt.close(fig)
 fig,axs=plt.subplots(1,2,figsize=(12,5),sharey=True)
 for ax,(preset,robot) in zip(axs,ROBOTS.items()):
  sub=summary[summary.preset_name==preset]
  for (slope,rough),label,color in zip(terrain_rows,terrain_labels,colors):
   q=sub[(sub.slope_deg==slope)&(sub.roughness_m==rough)].sort_values('load_frac')
   ax.plot(q.load_frac*100,q.fall_rate*100,marker='o',label=label,color=color)
  ax.set_title(robot); ax.set_xlabel('Additional torso mass (% of unloaded body mass)'); ax.grid(alpha=.25)
 axs[0].set_ylabel('Fall rate (% of attempts)'); axs[1].legend(fontsize=8)
 fig.suptitle('SIMULATION ONLY — fall rate in the confirmatory terrain sweep (15 attempts per setting)',y=1.03)
 fig.tight_layout(); fall_plot=run/'fall_rate_confirmatory.png'; fig.savefig(fall_plot,dpi=180,bbox_inches='tight'); plt.close(fig)
 outs={f'walks_{i}':p for i,p in enumerate(parts)}; outs.update(records=run/'records.csv',summary=run/'summary.csv',speed_plot=speed_plot,fall_plot=fall_plot)
 finish_run(run,outs,walks=len(records),falls=int(df.fell.sum()),grid_seconds=round(elapsed,2))
 print(summary.groupby(['preset_name','slope_deg','roughness_m'],sort=False).apply(lambda x:pd.Series({
   'avg_speed':np.average(x.mean_upright_net_mps.dropna(),weights=x.loc[x.mean_upright_net_mps.notna(),'n_upright']) if x.n_upright.sum() else np.nan,
   'avg_fall_rate':np.average(x.fall_rate,weights=x.n_total),
   'speed_at_0':x.loc[x.load_frac==0,'mean_upright_net_mps'].iloc[0],
   'speed_at_40':x.loc[x.load_frac==.4,'mean_upright_net_mps'].iloc[0]}),include_groups=False).round(3).to_string())
 print(f'\n{len(records)} walks, {int(df.fell.sum())} falls, {elapsed/60:.1f} minutes. Run: {run}')

if __name__=='__main__': main()
