EXP2 SUMMARY (N=200 training trajectories, T=100, seed 0). Cells: OL FIT / CL FIT [%], mean over the 100 test trajectories.
OL: fixed excitation record matched to the training sigma_r, from rest, noise-free plant.
CL: clean regulation test (r=0, v=0, x0~U(-10,10)^2).

Block A - noise-free training (sigma_v=0), excitation sweep

method                          sr=0.5            sr=1            sr=2            sr=5           sr=10           sr=20
Indirect ICI (SSM)       18.6/96.2       64.5/96.5       78.8/96.2       86.4/95.6       87.1/92.0       89.1/82.1    
Direct ICI (SSM)       -127.5/95.7      -27.6/95.4       68.7/95.4       79.0/95.6       83.3/92.3       86.1/81.5    
Direct OE (LSTM)       -462.4/81.6     -170.0/86.0      -64.9/83.3       45.2/86.1       76.1/85.2       82.3/81.4    
CLOE (LSTM)            -526.8/88.1     -136.3/89.8      -59.5/89.8       69.5/91.3       82.4/90.1       79.3/85.5    

Block B - AR(1) noise sweep (rho=0.9) at sigma_r=10

method                         sv=0.1         sv=0.2         sv=0.5           sv=1           sv=2
Indirect ICI (SSM)       86.8/92.1      86.2/91.8      84.4/91.7      74.1/89.6      61.0/82.8   
Direct ICI (SSM)         83.0/92.1      82.7/92.1      79.1/91.8      62.1/90.3      -6.9/87.9   
Direct OE (LSTM)         72.4/83.0      77.3/85.4      66.4/80.7      46.0/72.5     -36.1/43.5   
CLOE (LSTM)              79.0/87.1      80.2/89.8      70.4/82.8      39.2/77.1     -86.1/30.4   
