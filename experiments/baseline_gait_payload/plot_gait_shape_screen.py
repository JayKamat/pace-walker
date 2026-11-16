import argparse
from pathlib import Path

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

parser=argparse.ArgumentParser(description='Rebuild the gait-shape heatmap from a completed run.')
parser.add_argument('run_dir', type=Path, help='run folder containing records.csv')
args=parser.parse_args()
root=args.run_dir
df=pd.read_csv(root/'records.csv')
df['fell']=df['fell'].astype(bool)
df['preset_name']=df['gait'].str.extract(r'"preset":\s*"([^\"]+)"')
meta=pd.read_csv(root+'/summary.csv')
groups=['robot','frequency_hz','duty','hip_amp_deg','load_frac']
rows=[]
for key,g in df.groupby(groups,sort=False):
    robot,freq,duty,amp,load=key
    upright=g[~g.fell]
    rows.append(dict(robot=robot,frequency_hz=freq,duty=duty,hip_amp_deg=amp,load_frac=load,
        speed=upright.speed_mps.mean() if len(upright) else np.nan,
        fall=g.fell.mean(),forward=(g.speed_mps>0).mean()))
s=pd.DataFrame(rows)
loads=[0,.1,.2,.3,.4]; duties=[.5,.6,.7]; amps=[20,30,40]
conditions=[('leaper',1.5),('leaper_phys',1.5),('leaper_phys',1.7)]
fig,axs=plt.subplots(3,5,figsize=(15,9),sharex=True,sharey=True)
fig.subplots_adjust(left=.09,right=.91,bottom=.10,top=.86,wspace=.14,hspace=.3)
im=None
for i,(robot,freq) in enumerate(conditions):
  for j,load in enumerate(loads):
    ax=axs[i,j]
    sub=s[(s.robot==robot)&(s.frequency_hz==freq)&(s.load_frac==load)]
    grid=sub.pivot(index='duty',columns='hip_amp_deg',values='speed').reindex(index=duties,columns=amps)
    im=ax.imshow(grid.values,origin='lower',aspect='auto',cmap='coolwarm',vmin=-.15,vmax=.75)
    for y,d in enumerate(duties):
      for x,a in enumerate(amps):
        r=sub[(sub.duty==d)&(sub.hip_amp_deg==a)].iloc[0]
        text=(f"{r.speed:.2f}\nF {r.fall:.0%}\nP {r.forward:.0%}" if np.isfinite(r.speed)
              else f"no upright\nF {r.fall:.0%}\nP 0%")
        ax.text(x,y,text,ha='center',va='center',fontsize=6.2,
                color='white' if (not np.isfinite(r.speed) or r.speed<.22 or r.speed>.62) else 'black')
    if i==0: ax.set_title(f'{load:.0%} added mass')
    if j==0: ax.set_ylabel(f'{robot}\n{freq:g} Hz\nstance fraction')
    if i==2: ax.set_xlabel('Hip swing amplitude (degrees)')
    ax.set_xticks(range(3),[str(x) for x in amps]); ax.set_yticks(range(3),['0.50','0.60','0.70'])
fig.suptitle('SIMULATION ONLY — gait settings on flat ground (8 seeds per setting and load)\nCell: mean net speed while upright (m/s); fall rate and forward-progress rate',y=.96)
cax=fig.add_axes([.93,.18,.018,.64])
fig.colorbar(im,cax=cax,label='Mean net speed while upright (m/s)')
fig.savefig(root/'duty_stride_screen_refined.png',dpi=180,bbox_inches='tight')
