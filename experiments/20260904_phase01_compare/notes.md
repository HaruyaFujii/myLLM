# 3 実装の比較

- grad diff (step 0): torch 4.441e-16, mlx 6.400e-08
- param diff (step 200): torch 1.998e-15, mlx 6.573e-06
- final loss: mine 0.004177, torch 0.004177, mlx 0.004177
- time: mine 93.40s, torch 0.13s, mlx 0.34s

