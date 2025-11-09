# Loss-Landscape-Analysis-of-Scientific-Machine-Learning-Models

ALM experiment : 
nohup bash sh/alm/convection.sh > run_convection.out 2>&1 &
nohup bash sh/alm/reaction.sh > run_reaction.out 2>&1 &
nohup bash sh/alm/wave.sh > run_wave.out 2>&1 &
python visualize_phaseplot.py