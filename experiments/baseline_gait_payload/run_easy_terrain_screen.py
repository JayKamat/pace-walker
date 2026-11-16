import time
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from pace.paths import PROCESSED
from pace.runs import finish_run, start_run
from pace.sim.arcrl import cpg_controller_class
from pace.sim.rollout import walk_terrain_grid, write_walks

LOADS=[0,.1,.2,.3,.4]
SEEDS=list(range(30,36))
SLOPES=[0.,2.]
ROUGHNESS=[0.,.005]
STEPS=[0.]
HEADINGS=[0]
WORKERS=4
MAX_STEPS=1000
BASE=dict(duty=.60,knee_flex_deg=-60,ankle_lift_deg=80,front_push_deg=30)
SPECS={
  'terrain_leaper_f15_d60_a30':dict(robot='leaper',freq=1.5,amp=30),
  'terrain_phys_f15_d60_a30':dict(robot='leaper_phys',freq=1.5,amp=30),
  'terrain_phys_f15_d60_a40':dict(robot='leaper_phys',freq=1.5,amp=40),
  'terrain_phys_f17_d60_a30':dict(robot='leaper_phys',freq=1.7,amp=30),
}
PRESETS={name:dict(freq=s['freq'],duty=BASE['duty'],hip_amp_deg=s['amp'],
                   knee_flex_deg=BASE['knee_flex_deg'],ankle_lift_deg=BASE['ankle_lift_deg'],
                   front_push_deg=BASE['front_push_deg']) for name,s in SPECS.items()}
controller_cls=cpg_controller_class('leaper')
controller_cls.PRESETS={**controller_cls.PRESETS,**PRESETS}

def main():
  config={
    'stage':'validation on easy synthetic terrain',
    'terrain_grid':{'slope_degrees':SLOPES,'roughness_rms_m':ROUGHNESS,'step_m':STEPS,'heading_degrees':HEADINGS},
    'loads_fraction_of_unloaded_body_mass':LOADS,'seeds':SEEDS,
    'gaits':{n:{**SPECS[n],**BASE} for n in SPECS},'max_control_steps':MAX_STEPS,
    'workers':WORKERS,'roughness_note':'smooth random bumps with about 0.15 m width; 0.005 m RMS height',
  }
  run=start_run('baseline_easy_terrain_validation',config,seeds=SEEDS)
  t0=time.perf_counter()
  records=[]
  for robot in ['leaper','leaper_phys']:
    presets=[name for name,spec in SPECS.items() if spec['robot']==robot]
    records.extend(walk_terrain_grid(SLOPES,ROUGHNESS,STEPS,HEADINGS,LOADS,presets,SEEDS,
                                     MAX_STEPS,WORKERS,robot,'cpg',tile_seed=7))
  elapsed=time.perf_counter()-t0
  parts=write_walks(records,PROCESSED/'walks',part=run.name)
  df=pd.DataFrame([r.__dict__ for r in records])
  df['preset_name']=df.gait.str.extract(r'"preset":\s*"([^\"]+)"')
  for k in ['robot','freq','amp']:
    df[k]=df.preset_name.map(lambda n:SPECS[n][k])
  df['fell']=df.fell.astype(bool)
  df['forward']=df.speed_mps>0
  df['terrain']=df.apply(lambda r:f"{r.tile_id.split('_')[0]} | {r.tile_id.split('_')[1]}",axis=1)
  groups=['preset_name','robot','freq','amp','slope_deg','roughness_m','load_frac']
  # terrain parameters are in config/tile id; map them directly from each record's tile id
  # since WalkRecord intentionally keeps only tile_id.
  df['slope_deg']=df.tile_id.str.extract(r'^s([^_]+)').astype(float)
  df['roughness_m']=df.tile_id.str.extract(r'_r([^_]+)').astype(float)
  df.to_csv(run/'records.csv',index=False)
  rows=[]
  for key,g in df.groupby(groups,sort=False):
    preset,robot,freq,amp,slope,rough,load=key
    good=g[~g.fell]
    n=len(good); mean=good.speed_mps.mean() if n else np.nan
    ci=stats.t.ppf(.975,n-1)*stats.sem(good.speed_mps) if n>1 else np.nan
    rows.append(dict(preset_name=preset,robot=robot,freq=freq,amp=amp,slope_deg=slope,
      roughness_m=rough,load_frac=load,n_total=len(g),n_upright=n,
      fall_rate=g.fell.mean(),forward_rate=g.forward.mean(),mean_upright_net_mps=mean,
      ci_low_mps=mean-ci,ci_high_mps=mean+ci))
  summary=pd.DataFrame(rows)
  summary.to_csv(run/'summary.csv',index=False)
  terrains=[(0.,0.),(0.,.005),(2.,0.),(2.,.005)]
  colors=['#555555','#25865a','#2878b5','#d17922']
  labels=['flat, smooth','flat, 5 mm bumps','2° uphill, smooth','2° uphill, 5 mm bumps']
  cfgs=list(SPECS)
  fig,axs=plt.subplots(2,2,figsize=(13,8),sharex=True,sharey=True)
  for ax,preset in zip(axs.flat,cfgs):
    sub=summary[summary.preset_name==preset]
    for (slope,rough),color,label in zip(terrains,colors,labels):
      ss=sub[(sub.slope_deg==slope)&(sub.roughness_m==rough)].sort_values('load_frac')
      ax.errorbar(ss.load_frac*100,ss.mean_upright_net_mps,
        yerr=[ss.mean_upright_net_mps-ss.ci_low_mps,ss.ci_high_mps-ss.mean_upright_net_mps],
        color=color,marker='o',capsize=2,label=label)
    spec=SPECS[preset]
    ax.set_title(f"{spec['robot']} | {spec['freq']} Hz | hip swing {spec['amp']}°")
    ax.grid(alpha=.25)
  for ax in axs[-1,:]: ax.set_xlabel('Additional torso mass (% of unloaded body mass)')
  for ax in axs[:,0]: ax.set_ylabel('Mean net speed among upright walks (m/s)')
  axs[0,0].legend(fontsize=8,loc='best')
  fig.suptitle('SIMULATION ONLY — easy terrain check (6 seeds per gait, terrain and load)\nError bars: 95% t intervals; negative values mean net movement backward',y=1.02)
  fig.tight_layout()
  speed_plot=run/'terrain_speed_by_load.png'; fig.savefig(speed_plot,dpi=180,bbox_inches='tight'); plt.close(fig)
  fig,axs=plt.subplots(2,2,figsize=(13,8),sharex=True,sharey=True)
  for ax,preset in zip(axs.flat,cfgs):
    sub=summary[summary.preset_name==preset]
    for (slope,rough),color,label in zip(terrains,colors,labels):
      ss=sub[(sub.slope_deg==slope)&(sub.roughness_m==rough)].sort_values('load_frac')
      ax.plot(ss.load_frac*100,ss.fall_rate*100,color=color,marker='o',label=label)
    spec=SPECS[preset]
    ax.set_title(f"{spec['robot']} | {spec['freq']} Hz | hip swing {spec['amp']}°")
    ax.grid(alpha=.25)
  for ax in axs[-1,:]: ax.set_xlabel('Additional torso mass (% of unloaded body mass)')
  for ax in axs[:,0]: ax.set_ylabel('Fall rate (% of attempts)')
  axs[0,0].legend(fontsize=8,loc='best')
  fig.suptitle('SIMULATION ONLY — falls on easy terrain (6 attempts per setting and load)',y=1.02)
  fig.tight_layout()
  fall_plot=run/'terrain_fall_rates.png'; fig.savefig(fall_plot,dpi=180,bbox_inches='tight'); plt.close(fig)
  outputs={f'walks_{i}':p for i,p in enumerate(parts)}
  outputs.update(records=run/'records.csv',summary=run/'summary.csv',speed_plot=speed_plot,fall_plot=fall_plot)
  finish_run(run,outputs,walks=len(records),falls=int(df.fell.sum()),grid_seconds=round(elapsed,2))
  print(summary.groupby(['preset_name','slope_deg','roughness_m'],sort=False).agg(
      avg_upright_speed=('mean_upright_net_mps','mean'),
      avg_fall_rate=('fall_rate','mean'),avg_forward_rate=('forward_rate','mean')).round(3).to_string())
  print(f"\n{len(records)} walks, {int(df.fell.sum())} falls, {elapsed/60:.1f} minutes. Run: {run}")

if __name__=='__main__': main()
