"""Supplementary figure of example series from six domains. Default: selects the examples from the prepared panels
(split 0 TRAIN rows only) and writes the plotted values. EDA_FROM_CSV=1 redraws the figure from
audit/dataset_example_values.csv, for readers without the restricted panels. Output ../outputs/figures."""
from pathlib import Path
import os,json,hashlib
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap,BoundaryNorm
ROOT=Path(__file__).resolve().parents[1]/'msf_20261120'; OUT=ROOT.parent/'outputs'; AUD=ROOT/'audit'
CSVMODE=os.environ.get('EDA_FROM_CSV')=='1'
if CSVMODE:
 import csv as _csv
 _rows=list(_csv.DictReader(open(ROOT/'audit'/'dataset_example_values.csv')))
specs=[
 ('Clinical','PhysioNet 2019 sepsis','sepsisc','f4',ROOT/'f4/data/sepsisc.npz',0,'Heart rate (bpm)','ICU hour',90,['Before alert','Sepsis alert'],20),
 ('Human activity','UCI HAR','harc','f3',ROOT/'f3/data/harc.npz',0,'Mean total acceleration, x (g)','Recorded window order',120,['Walk','Upstairs','Downstairs','Sit','Stand','Lie'],60),
 ('Industrial','Azure maintenance','azurec','f4',ROOT/'f4/data/azurec.npz',3,'Vibration (source units)','Hour',160,['No failure ≤24 h','Failure ≤24 h'],120),
 ('Environmental','GHCN Indonesia','ghcnidc','f4',ROOT/'f4/data/ghcnidc.npz',0,'Precipitation (mm)','Recorded day order',140,['Dry','0.5–20','20–50','≥50 mm'],100),
 ('Network security','UNSW-NB15','unsw','f2',ROOT/'f2/data/unsw.npz',0,'Flow duration (s; log scale)','Connection order',100,['Benign','Attack'],80),
 ('Retail','Online Retail II','retailc','f3',ROOT/'kts/data/retailc.npz',1,'Items per invoice','Invoice order',35,['No return ≤90 d','Return 1–90 d'],6)]
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':7.5,'pdf.fonttype':42})
fig=plt.figure(figsize=(7.2,6.4));outer=fig.add_gridspec(3,2,left=.085,right=.975,bottom=.075,top=.95,hspace=.42,wspace=.38)
audit=[]
plot_records=[]
for pos,(domain,name,ds,w,path,ch,ylab,xlab,width,labels,minlen) in enumerate(specs):
 if CSVMODE:
  R=[r for r in _rows if r['dataset']==ds]
  vals=np.array([float(r['value']) for r in R]); gt=np.array([int(r['ground_truth']) for r in R]); ix=np.array([int(r['panel_row']) for r in R])
  time=np.zeros(max(ix)+1,dtype=np.int64); time[ix]=[int(r['time']) for r in R]; unit=int(R[0]['unit']); xx=np.arange(len(ix))
 else:
   with np.load(path,allow_pickle=True) as z:
    X=z['X']; y=z['y']; u=z['unit']; time=z['time']; order=z['order']; protocol=str(z['split'])
   with np.load(ROOT/w/'manifest'/f'{ds}_o0.npz') as m:
    tr=np.concatenate([m['train'],m['reference']]); te=m['test']
   assert not np.intersect1d(tr,te).size
   if protocol=='unit': eligible=np.isin(u,np.unique(u[tr]))
   else:eligible=time<=time[tr].max()
   eligible&=(y>=0)
   choices=[]
   for unit in np.unique(u[tr]):
    ix=np.flatnonzero(eligible&(u==unit));ix=ix[np.argsort(order[ix],kind='stable')]
    if len(ix)<minlen or len(np.unique(y[ix]))<2:continue
    if np.isfinite(X[ix,ch]).mean()<.65:continue
    choices.append((unit,ix));break
   assert choices,ds
   unit,ix=choices[0]
   transitions=np.flatnonzero(np.diff(y[ix])!=0)+1
   center=int(transitions[0]);start=max(0,center-width//2); ix=ix[start:start+width]
   assert not np.intersect1d(ix,te).size,(ds,'TEST overlap')
   vals=X[ix,ch]; gt=y[ix]; xx=np.arange(len(ix))
 if not CSVMODE:
  for j,i in enumerate(ix): plot_records.append([ds,int(unit),int(i),int(time[i]),int(order[i]),ch,float(vals[j]),int(gt[j])])
 if ds=='sepsisc':xx=time[ix]
 elif ds=='azurec':xx=time[ix]-time[ix][0]
 gs=outer[pos//2,pos%2].subgridspec(3,1,height_ratios=[3.2,.65,1.6],hspace=.12)
 ax=fig.add_subplot(gs[0]);band=fig.add_subplot(gs[1],sharex=ax);legendax=fig.add_subplot(gs[2]);legendax.axis('off')
 ax.plot(xx,vals,c='#236d9d',lw=1)
 if ds=='unsw':ax.set_yscale('symlog',linthresh=.001)
 ax.set_ylabel(ylab,fontsize=7);ax.tick_params(labelbottom=False,labelsize=6.5);ax.grid(axis='y',alpha=.18)
 ax.set_title(f'({chr(97+pos)}) {domain}: {name}',loc='left',fontsize=7.8,fontweight='bold',pad=5)
 colors=['#cbd5df','#ce6848'] if len(labels)==2 else ['#e1c95a','#5f9bba','#d47457','#86ac75','#9975ac','#71bfb0'][:len(labels)]
 # GT bands describe labels, not model output; equal-width cells show observation order.
 band.pcolormesh(np.r_[xx,xx[-1]+1]-.5,[0,1],gt[None,:],cmap=ListedColormap(colors),norm=BoundaryNorm(np.arange(len(labels)+1)-.5,len(labels)),rasterized=True)
 band.set_yticks([.5],['GT']);band.tick_params(axis='y',length=0);legendax.text(.5,.72,xlab,ha='center',va='top',fontsize=7,transform=legendax.transAxes);band.tick_params(axis='x',labelsize=6.5)
 from matplotlib.patches import Patch
 legendax.legend(handles=[Patch(facecolor=c,label=l) for c,l in zip(colors,labels)],loc='lower left',bbox_to_anchor=(0,-.35),ncol=3 if len(labels)==6 else 2,fontsize=5.8,frameon=False,handlelength=.8,columnspacing=.6,borderaxespad=0)
 for a in [ax,band]:a.spines[['top','right']].set_visible(False)
 if CSVMODE: continue
 trainlabels=y[tr]; classes,counts=np.unique(trainlabels[trainlabels>=0],return_counts=True)
 audit.append(dict(domain=domain,dataset=ds,name=name,panel_path=str(path),panel_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),manifest_path=str(ROOT/w/'manifest'/f'{ds}_o0.npz'),manifest_sha256=hashlib.sha256((ROOT/w/'manifest'/f'{ds}_o0.npz').read_bytes()).hexdigest(),unit=int(unit),example_indices=ix.tolist(),time_start=int(time[ix[0]]),time_end=int(time[ix[-1]]),channel=ch,n_train=int(len(tr)),train_missing_pct=float(100*(~np.isfinite(X[tr])).mean()),class_counts={int(k):int(v) for k,v in zip(classes,counts)},minority_pct=float(100*counts.min()/counts.sum()),train_units=int(len(np.unique(u[tr]))),example_test_overlap=0,protocol=protocol))
for ext in ['pdf','png','svg']:fig.savefig(OUT/'figures'/f'fig_dataset_examples.{ext}',dpi=240,facecolor='white',bbox_inches='tight',pad_inches=.06)
if not CSVMODE: (OUT/'figures'/'dataset_examples_audit.json').write_text(json.dumps(dict(scope='Descriptive post-experiment EDA on split-0 TRAIN only. Examples first qualifying unit with label transition; never chosen by model performance.',records=audit),indent=2))
if not CSVMODE:
 for r in audit:print(r['dataset'],r['unit'],r['n_train'],round(r['minority_pct'],2),round(r['train_missing_pct'],2))

import csv
if not CSVMODE:
 with (OUT/'figures/dataset_example_values.csv').open('w',newline='') as f:
  w=csv.writer(f);w.writerow(['dataset','unit','panel_row','time','order','channel','value','ground_truth']);w.writerows(plot_records)
