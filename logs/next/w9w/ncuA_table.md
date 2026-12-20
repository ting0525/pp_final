
### moto128（一次管線的聚合 kernel 加總；W1、W9q 8 次啟動，W9、W9w 1 次）

| 指標 | W1 | W9q | W9 | W9w |
|---|---|---|---|---|
| time ms | 7.833 | 5.673 | 4.314 | 3.573 |
| warp 指令 G | 2.111 | 2.111 | 2.111 | 2.076 |
| RED 指令 M | 0 | 23.71 | 23.71 | 11.86 |
| LD 指令 M | 71.14 | 59.28 | 59.28 | 59.28 |
| ST 指令 M | 11.86 | 0 | 0 | 0 |
| L1 RED sector M | 0 | 189.7 | 189.7 | 94.85 |
| L2 RED request M | 0 | 47.42 | 47.42 | 23.71 |
| L2 RED sector M | 0 | 189.7 | 189.7 | 94.85 |
| L2 讀 sector M | 136.2 | 41.34 | 41.93 | 40.29 |
| L2 寫 sector M | 96.47 | 1.624 | 1.615 | 1.622 |
| L2 命中 % | 55.48 | 55.82 | 66.52 | 44.55 |
| L2 RED 命中 % | 0 | 50 | 61.73 | 25.89 |
| DRAM 讀 GB | 3.226 | 3.225 | 2.456 | 2.379 |
| DRAM 寫 GB | 2.773 | 2.821 | 2.73 | 2.574 |
| DRAM % | 43.39 | 60.38 | 68.12 | 78.54 |
| L2 % | 14.92 | 34.76 | 45.44 | 35.55 |
| eligible/cycle | 0.2469 | 0.3654 | 0.73 | 0.75 |
| issue % | 20.72 | 28.61 | 33.28 | 37.46 |
| top stalls | long_scoreboard_pipe_l1tex 8.4, long_scoreboard 8.4, selected 1.0 | long_scoreboard_pipe_l1tex 5.5, long_scoreboard 5.5, selected 1.0 | long_scoreboard_pipe_l1tex 16.9, long_scoreboard 16.9, lg_throttle 4.9 | long_scoreboard_pipe_l1tex 21.5, long_scoreboard 21.5, mio_throttle_pipe_mio 1.1 |

### motofull（一次管線的聚合 kernel 加總；W1、W9q 8 次啟動，W9、W9w 1 次）

| 指標 | W1 | W9q | W9 | W9w |
|---|---|---|---|---|
| time ms | 38.58 | 54.35 | 52.44 | 39.45 |
| warp 指令 G | 14.98 | 15.46 | 15.46 | 15.08 |
| RED 指令 M | 0 | 189.7 | 189.7 | 94.85 |
| LD 指令 M | 521.7 | 426.8 | 426.8 | 426.8 |
| ST 指令 M | 94.85 | 0 | 0 | 0 |
| L1 RED sector M | 0 | 3035 | 3035 | 1518 |
| L2 RED request M | 0 | 758.8 | 758.8 | 379.4 |
| L2 RED sector M | 0 | 3035 | 3035 | 1518 |
| L2 讀 sector M | 1134 | 312.7 | 1166 | 1271 |
| L2 寫 sector M | 767.8 | 3.268 | 3.264 | 3.292 |
| L2 命中 % | 57.87 | 76.25 | 80.89 | 70.46 |
| L2 RED 命中 % | 0 | 75 | 75.3 | 50.66 |
| DRAM 讀 GB | 25.3 | 25.37 | 26.21 | 26.39 |
| DRAM 寫 GB | 24.08 | 24.12 | 24.21 | 24.19 |
| DRAM % | 72.53 | 51.59 | 54.48 | 72.65 |
| L2 % | 24.44 | 55.39 | 62.97 | 47.15 |
| eligible/cycle | 0.3675 | 0.2844 | 0.35 | 0.46 |
| issue % | 27.38 | 20.63 | 18.89 | 24.87 |
| top stalls | long_scoreboard_pipe_l1tex 12.8, long_scoreboard 12.8, selected 1.0 | long_scoreboard_pipe_l1tex 13.8, long_scoreboard 13.8, lg_throttle 2.5 | long_scoreboard_pipe_l1tex 19.0, long_scoreboard 19.0, lg_throttle 18.9 | long_scoreboard_pipe_l1tex 22.2, long_scoreboard 22.2, lg_throttle 8.2 |
