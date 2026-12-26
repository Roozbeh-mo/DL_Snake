| Model | Train config change | Mean | Median | Std | Min | Max | Δ vs Baseline | Δ vs Control | Self-death % | Wall % | Timeout % | Reckless fatal % |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | — (same as baseline) | 34.51 | 35.0 | 6.84 | 10 | 53 | +0.00 | -2.93 | 74.8 | 24.8 | 0.4 | 72.7 |
| control_repro | — (same as baseline) | 37.44 | 38.0 | 7.11 | 16 | 56 | +2.93 | — | 72.6 | 27.2 | 0.2 | 69.1 |
| exp_gamma_099 | training.gamma=0.99 | 40.20 | 40.0 | 6.85 | 22 | 61 | +5.69 | +2.76 | 76.4 | 22.2 | 1.4 | 90.3 |
| exp_eps_decay_0997 | training.epsilon_decay=0.997 | 36.98 | 37.0 | 7.57 | 14 | 58 | +2.47 | -0.46 | 71.8 | 28.2 | 0.0 | 54.4 |
| exp_batch_128 | training.batch_size=128 | 36.65 | 37.0 | 6.74 | 16 | 56 | +2.14 | -0.79 | 78.0 | 22.0 | 0.0 | 54.4 |
| exp_repeat_penalty_050 | reward.repeat_penalty=0.5 | 36.09 | 36.0 | 7.52 | 12 | 60 | +1.58 | -1.35 | 83.0 | 17.0 | 0.0 | 78.2 |
| exp_neurons_256 | training.neurons=256 | 35.08 | 36.0 | 7.47 | 6 | 55 | +0.57 | -2.35 | 79.0 | 21.0 | 0.0 | 45.6 |
| val_control_seed2027 | — (same as baseline) | 35.33 | 36.0 | 7.55 | 10 | 60 | +0.82 | -2.11 | 74.6 | 25.4 | 0.0 | 46.6 |
| val_gamma_099_seed2027 | training.gamma=0.99 | 38.96 | 39.0 | 6.39 | 19 | 57 | +4.45 | +1.52 | 63.8 | 36.0 | 0.2 | 95.0 |
