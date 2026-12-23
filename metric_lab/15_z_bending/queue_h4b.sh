#!/bin/bash
# targeted H4b retrainings, one at a time; a collapsed latent (TRAIN sd < .1, blind) gets exactly one second training seed.  bash queue_h4b.sh toy:beta ...
P=/d/Programs/anaconda_new/envs/py11/python; F=../../outputs/metric_lab/15_z_bending/train.log; export PYTHONIOENCODING=utf-8
for a in "$@"; do
  $P -W ignore train.py $a >> $F 2>&1
  $P -W ignore -c "import sys; from bend import *; t,b='$a'.split(':'); p=next(p for x,r,p in runs(t) if abs(x-float(b))<1e-9 and r==1); z=np.load(p); s=z['z'][z['train_ids']].std(0).min(); print('CHECK $a min sd',round(float(s),3),flush=True); sys.exit(3 if s<.1 else 0)" >> $F 2>&1
  if [ $? -eq 3 ]; then $P -W ignore train.py $a:2 >> $F 2>&1; fi
done
grep "DONE\|FAILED\|CHECK" $F
