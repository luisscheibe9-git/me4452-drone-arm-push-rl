Push, paddle, PPO. Full observation (34 entries) vs relative-only (19 entries). Test: 100 episodes, seeds 100000-100099. Drift and noise: 50 episodes, seeds 300000-300049.

| group | run | steps_M | minutes | test_success | test_dist_cm | drift 0 cm | drift 1 cm | drift 2 cm | drift 4 cm | obs noise 5 mm | obs noise 1 cm |
|---|---|---|---|---|---|---|---|---|---|---|---|
| full (34) | push_paddle_ppo_s0 | 1.10 | 7.80 | 0.96 | 3.55 | 1.00 | 0.90 | 0.90 | 0.52 | 0.88 | 0.62 |
| full (34) | push_paddle_ppo_s1 | 1.30 | 9.20 | 1.00 | 3.36 | 1.00 | 0.92 | 0.92 | 0.48 | 0.54 | 0.32 |
| full (34) | push_paddle_ppo_s2 | 0.95 | 6.60 | 0.96 | 3.80 | 0.94 | 0.94 | 0.88 | 0.70 | 0.78 | 0.64 |
| relative (19) | push_paddle_ppo_rel_s0 | 0.90 | 3.80 | 0.99 | 3.01 | 0.96 | 0.94 | 0.94 | 0.76 | 0.94 | 0.94 |
| relative (19) | push_paddle_ppo_rel_s1 | 0.95 | 4.00 | 0.94 | 3.71 | 0.98 | 0.94 | 0.84 | 0.50 | 0.86 | 0.50 |
| relative (19) | push_paddle_ppo_rel_s2 | 0.60 | 3.50 | 0.97 | 3.58 | 0.98 | 0.98 | 0.82 | 0.56 | 0.92 | 0.78 |

Mean over 3 seeds (min-max):

| group | steps_M | minutes | test_success | test_dist_cm | drift 0 cm | drift 1 cm | drift 2 cm | drift 4 cm | obs noise 5 mm | obs noise 1 cm |
|---|---|---|---|---|---|---|---|---|---|---|
| full (34) | 1.12 (0.95-1.30) | 7.87 (6.60-9.20) | 0.97 (0.96-1.00) | 3.57 (3.36-3.80) | 0.98 (0.94-1.00) | 0.92 (0.90-0.94) | 0.90 (0.88-0.92) | 0.57 (0.48-0.70) | 0.73 (0.54-0.88) | 0.53 (0.32-0.64) |
| relative (19) | 0.82 (0.60-0.95) | 3.77 (3.50-4.00) | 0.97 (0.94-0.99) | 3.44 (3.01-3.71) | 0.97 (0.96-0.98) | 0.95 (0.94-0.98) | 0.87 (0.82-0.94) | 0.61 (0.50-0.76) | 0.91 (0.86-0.94) | 0.74 (0.50-0.94) |
