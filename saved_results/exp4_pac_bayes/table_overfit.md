Exp4 overfit vs PAC-Bayes, SVGD (NXI=L=12, sv=0.5, floor=0.25). Capacity note: this REN is LARGER than the paper's standard 8-layer/744-param REN (deliberately, to make overfitting possible).

train/test = raw MSE of the CERTIFIED quantity S(r) vs. noisy y (Theorem 2's own object); gap = test - train.
OL FIT / CL-clean FIT = DEPLOYMENT diagnostics (free-run vs. the noise-free plant / clean closed loop) -- NOT the certified quantity; PAC values are mean [min, max] over the 8 SVGD particles.
bound = Theorem-2/Eq.23 bound on the bounded loss (certified, incl. Hoeffding MC correction); t80/t50 = VALID Markov tail statements P(mse > t_p) <= p at p=0.8/0.5, t_p = gamma*atanh(bound/p) (replaces the the optimistic gamma*atanh(bound) transform; t_p is finite only when bound < p, so t80 fires from N>=8 and t50 only where bound<0.5). gamma is fixed at 10.

N=1   prior only     train  ---     test  ---     gap  ---     OL  86.6 / CL  84.5     bound --- / --- / ---
N=1   ERM scratch    train 0.008  test 10.452  gap 10.445  OL  15.5 / CL  13.7     bound --- / --- / ---
N=1   ERM fine-tune  train 0.006  test 8.297  gap  8.291  OL  19.8 / CL  22.3     bound --- / --- / ---
N=1   PAC-Bayes (a small)  train 0.411  test 0.526  gap  0.115  OL  86.5[82,88] / CL  84.5[83,85]  bound 1.764 / t80 inf / t50 inf
N=1   PAC-Bayes (a large)  train 0.309  test 0.822  gap  0.513  OL  77.9[60,87] / CL  80.0[62,88]  bound inf / t80 inf / t50 inf
N=1   PAC (L2 prior, 1-stage) train 15.352  test 12.883  gap -2.469  OL   3.4[-24,12] / CL   3.1[-10,17]  bound inf / t80 inf / t50 inf

N=2   prior only     train  ---     test  ---     gap  ---     OL  86.6 / CL  84.5     bound --- / --- / ---
N=2   ERM scratch    train 0.025  test 6.958  gap  6.934  OL  32.6 / CL  31.6     bound --- / --- / ---
N=2   ERM fine-tune  train 0.026  test 6.572  gap  6.546  OL  32.3 / CL  32.7     bound --- / --- / ---
N=2   PAC-Bayes (a small)  train 0.407  test 0.521  gap  0.115  OL  86.5[82,88] / CL  84.6[83,85]  bound 1.283 / t80 inf / t50 inf
N=2   PAC-Bayes (a large)  train 0.317  test 0.744  gap  0.427  OL  78.7[65,89] / CL  81.5[66,87]  bound inf / t80 inf / t50 inf
N=2   PAC (L2 prior, 1-stage) train 9.412  test 12.070  gap  2.658  OL   5.4[-8,14] / CL   5.7[-6,19]  bound inf / t80 inf / t50 inf
N=2   PAC (L2, 2-stage)    train 9.354  test 8.212  gap -1.142  OL  22.9[14,32] / CL  23.2[19,27]  bound inf / t80 inf / t50 inf

N=4   prior only     train  ---     test  ---     gap  ---     OL  86.6 / CL  84.5     bound --- / --- / ---
N=4   ERM scratch    train 0.107  test 1.188  gap  1.081  OL  67.7 / CL  72.1     bound --- / --- / ---
N=4   ERM fine-tune  train 0.095  test 0.955  gap  0.860  OL  72.9 / CL  75.8     bound --- / --- / ---
N=4   PAC-Bayes (a small)  train 0.481  test 0.516  gap  0.035  OL  86.3[83,87] / CL  84.7[83,86]  bound 0.947 / t80 inf / t50 inf
N=4   PAC-Bayes (a large)  train 0.353  test 0.468  gap  0.115  OL  83.6[79,89] / CL  87.1[81,91]  bound inf / t80 inf / t50 inf
N=4   PAC (L2 prior, 1-stage) train 9.364  test 11.034  gap  1.670  OL   7.0[2,18] / CL   9.3[1,24]  bound inf / t80 inf / t50 inf
N=4   PAC (L2, 2-stage)    train 2.723  test 4.797  gap  2.074  OL  44.8[36,54] / CL  44.1[37,54]  bound 1.544 / t80 inf / t50 inf

N=8   prior only     train  ---     test  ---     gap  ---     OL  86.6 / CL  84.5     bound --- / --- / ---
N=8   ERM scratch    train 0.173  test 0.623  gap  0.450  OL  82.3 / CL  83.9     bound --- / --- / ---
N=8   ERM fine-tune  train 0.159  test 0.459  gap  0.300  OL  84.6 / CL  86.4     bound --- / --- / ---
N=8   PAC-Bayes (a small)  train 0.457  test 0.510  gap  0.052  OL  86.4[84,88] / CL  84.9[84,86]  bound 0.696 / t80 13.40 / t50 inf
N=8   PAC-Bayes (a large)  train 0.321  test 0.377  gap  0.056  OL  88.2[84,92] / CL  89.7[87,92]  bound inf / t80 inf / t50 inf
N=8   PAC (L2 prior, 1-stage) train 8.573  test 10.181  gap  1.608  OL  10.2[1,21] / CL  13.2[1,27]  bound inf / t80 inf / t50 inf
N=8   PAC (L2, 2-stage)    train 1.146  test 1.164  gap  0.018  OL  74.9[59,81] / CL  76.2[58,83]  bound 1.058 / t80 inf / t50 inf

N=16  prior only     train  ---     test  ---     gap  ---     OL  86.8 / CL  84.3     bound --- / --- / ---
N=16  ERM scratch    train 0.216  test 0.356  gap  0.141  OL  89.1 / CL  90.3     bound --- / --- / ---
N=16  ERM fine-tune  train 0.207  test 0.357  gap  0.150  OL  88.8 / CL  90.3     bound --- / --- / ---
N=16  PAC-Bayes (a small)  train 0.435  test 0.497  gap  0.062  OL  86.9[86,88] / CL  85.1[84,86]  bound 0.520 / t80 7.76 / t50 inf
N=16  PAC-Bayes (a large)  train 0.330  test 0.349  gap  0.019  OL  89.6[87,92] / CL  90.6[89,92]  bound inf / t80 inf / t50 inf
N=16  PAC (L2 prior, 1-stage) train 9.789  test 10.795  gap  1.006  OL   8.3[-3,21] / CL  10.3[1,22]  bound inf / t80 inf / t50 inf
N=16  PAC (L2, 2-stage)    train 0.431  test 0.429  gap -0.002  OL  86.5[84,90] / CL  87.7[86,90]  bound 0.687 / t80 12.90 / t50 inf

N=32  prior only     train  ---     test  ---     gap  ---     OL  87.9 / CL  84.5     bound --- / --- / ---
N=32  ERM scratch    train 0.242  test 0.300  gap  0.059  OL  93.1 / CL  93.6     bound --- / --- / ---
N=32  ERM fine-tune  train 0.240  test 0.297  gap  0.057  OL  92.8 / CL  93.4     bound --- / --- / ---
N=32  PAC-Bayes (a small)  train 0.446  test 0.487  gap  0.041  OL  87.9[87,88] / CL  85.4[85,86]  bound 0.410 / t80 5.65 / t50 11.54
N=32  PAC-Bayes (a large)  train 0.304  test 0.317  gap  0.013  OL  91.7[91,93] / CL  92.3[91,93]  bound inf / t80 inf / t50 inf
N=32  PAC (L2 prior, 1-stage) train 11.958  test 12.435  gap  0.477  OL   5.4[5,6] / CL   4.2[4,4]  bound inf / t80 inf / t50 inf
N=32  PAC (L2, 2-stage)    train 0.385  test 0.383  gap -0.002  OL  87.4[87,88] / CL  89.3[89,90]  bound 0.516 / t80 7.68 / t50 inf

N=64  prior only     train  ---     test  ---     gap  ---     OL  87.9 / CL  84.5     bound --- / --- / ---
N=64  ERM scratch    train 0.248  test 0.274  gap  0.026  OL  95.2 / CL  95.5     bound --- / --- / ---
N=64  ERM fine-tune  train 0.250  test 0.288  gap  0.038  OL  94.2 / CL  94.4     bound --- / --- / ---
N=64  PAC-Bayes (a small)  train 0.364  test 0.376  gap  0.011  OL  89.3[88,90] / CL  89.2[89,90]  bound inf / t80 inf / t50 inf
N=64  PAC-Bayes (a large)  train 0.305  test 0.309  gap  0.003  OL  92.1[91,93] / CL  92.8[92,94]  bound inf / t80 inf / t50 inf
N=64  PAC (L2 prior, 1-stage) train 10.949  test 11.863  gap  0.914  OL   5.9[4,9] / CL   6.1[3,14]  bound inf / t80 inf / t50 inf
N=64  PAC (L2, 2-stage)    train 0.306  test 0.305  gap -0.001  OL  92.9[91,94] / CL  93.3[92,94]  bound 0.372 / t80 5.04 / t50 9.62

