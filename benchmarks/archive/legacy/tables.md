**CPU, N = 1024, train** (ms / peak MiB)

| d | fltorch | double autograd | torch.func hessian | torch.func jvp of grad |
|---:|---:|---:|---:|---:|
| 2 | 5.4 / 14 | 7.7 / 15 | 13.2 / 14 | 12.3 / 14 |
| 4 | 6.5 / 19 | 13.7 / 27 | 15.4 / 23 | 14.3 / 23 |
| 8 | 9.0 / 29 | 25.7 / 50 | 22.5 / 42 | 21.1 / 41 |
| 16 | 16.5 / 47 | 50.0 / 97 | 43.3 / 78 | 40.5 / 77 |
| 32 | 30.9 / 83 | 100.0 / 192 | 89.1 / 153 | 86.3 / 149 |

**CPU, N = 1024, evaluate** (ms / peak MiB)

| d | fltorch | double autograd | torch.func hessian | torch.func jvp of grad |
|---:|---:|---:|---:|---:|
| 2 | 2.0 / 5 | 2.3 / 4 | 5.6 / 6 | 4.9 / 8 |
| 4 | 2.2 / 7 | 3.8 / 4 | 6.3 / 10 | 5.5 / 13 |
| 8 | 2.7 / 11 | 6.8 / 4 | 8.8 / 18 | 7.5 / 23 |
| 16 | 5.8 / 19 | 12.8 / 4 | 16.8 / 35 | 15.0 / 43 |
| 32 | 12.5 / 35 | 25.3 / 4 | 34.0 / 70 | 31.5 / 83 |

**CUDA, N = 1024, train** (ms / peak MiB)

| d | fltorch | double autograd | torch.func hessian | torch.func jvp of grad |
|---:|---:|---:|---:|---:|
| 2 | 5.0 / 14 | 9.2 / 15 | 14.2 / 14 | 13.2 / 14 |
| 4 | 4.9 / 20 | 15.7 / 27 | 14.1 / 23 | 13.1 / 23 |
| 8 | 5.0 / 29 | 28.8 / 50 | 14.1 / 42 | 13.2 / 41 |
| 16 | 4.9 / 49 | 55.0 / 98 | 14.1 / 78 | 13.1 / 77 |
| 32 | 5.0 / 89 | 108.2 / 196 | 14.1 / 153 | 13.1 / 149 |

**CUDA, N = 1024, evaluate** (ms / peak MiB)

| d | fltorch | double autograd | torch.func hessian | torch.func jvp of grad |
|---:|---:|---:|---:|---:|
| 2 | 1.9 / 4 | 3.0 / 4 | 6.5 / 6 | 5.9 / 8 |
| 4 | 1.9 / 7 | 5.0 / 4 | 6.5 / 10 | 5.9 / 13 |
| 8 | 1.9 / 9 | 8.9 / 4 | 6.5 / 18 | 5.9 / 23 |
| 16 | 1.9 / 15 | 16.8 / 4 | 6.5 / 35 | 5.9 / 43 |
| 32 | 1.9 / 27 | 32.8 / 4 | 6.5 / 70 | 5.9 / 83 |

**CUDA, N = 16384, train** (ms / peak MiB)

| d | fltorch | double autograd | torch.func hessian | torch.func jvp of grad |
|---:|---:|---:|---:|---:|
| 2 | 6.1 / 224 | 9.8 / 245 | 13.8 / 228 | 13.1 / 228 |
| 4 | 7.6 / 304 | 17.1 / 430 | 16.3 / 373 | 15.6 / 372 |
| 8 | 11.0 / 465 | 31.8 / 804 | 22.4 / 664 | 22.6 / 660 |
| 16 | 17.8 / 749 | 61.1 / 1563 | 39.2 / 1252 | 39.5 / 1236 |
| 32 | 30.3 / 1324 | 120.1 / 3130 | 74.2 / 2452 | 74.0 / 2388 |

**CUDA, N = 16384, evaluate** (ms / peak MiB)

| d | fltorch | double autograd | torch.func hessian | torch.func jvp of grad |
|---:|---:|---:|---:|---:|
| 2 | 2.2 / 72 | 3.0 / 60 | 6.5 / 96 | 5.9 / 124 |
| 4 | 2.7 / 96 | 4.9 / 60 | 6.5 / 161 | 6.2 / 204 |
| 8 | 3.7 / 144 | 8.8 / 61 | 8.3 / 293 | 8.1 / 365 |
| 16 | 5.7 / 240 | 16.5 / 61 | 14.3 / 561 | 14.1 / 685 |
| 32 | 10.2 / 432 | 32.0 / 62 | 26.9 / 1122 | 26.7 / 1326 |

**LM step** (ms)

| device | P | N | Jacobian | P x P solve | Woodbury solve |
|---|---:|---:|---:|---:|---:|
| CPU | 641 | 512 | 4.7 | 2.9 | 2.1 |
| CPU | 2305 | 512 | 6.4 | 45.8 | 5.3 |
| CPU | 4993 | 512 | 8.4 | 326.6 | 10.0 |
| CPU | 8705 | 512 | 10.9 | 1340.0 | 16.7 |
| CUDA | 641 | 512 | 6.7 | 4.1 | 3.5 |
| CUDA | 2305 | 512 | 6.7 | 8.1 | 6.6 |
| CUDA | 4993 | 512 | 6.7 | 22.7 | 5.7 |
| CUDA | 8705 | 512 | 6.7 | 67.4 | 6.1 |

**Chunked LM step, 1024 points per chunk** (ms / peak MiB)

| device | P | N | step | step_chunked |
|---|---:|---:|---:|---:|
| CPU | 1249 | 4096 | 60 / 92 | 64 / 36 |
| CPU | 2641 | 4096 | 220 / 242 | 219 / 160 |
| CPU | 1249 | 16384 | 210 / 363 | 219 / 36 |
| CPU | 2641 | 16384 | 663 / 637 | 643 / 160 |
| CPU | 1249 | 32768 | 421 / 724 | 427 / 36 |
| CPU | 2641 | 32768 | 1380 / 1272 | 1353 / 160 |
| CUDA | 1249 | 4096 | 15 / 118 | 37 / 59 |
| CUDA | 2641 | 4096 | 23 / 224 | 86 / 161 |
| CUDA | 1249 | 16384 | 35 / 469 | 116 / 59 |
| CUDA | 2641 | 16384 | 63 / 893 | 242 / 161 |
| CUDA | 1249 | 32768 | 66 / 939 | 221 / 59 |
| CUDA | 2641 | 32768 | 118 / 1786 | 449 / 161 |

**Convergence** (relative L2 error, median and range over seeds)

| problem | method | time [s] | error | range | seeds |
|---|---|---:|---:|---:|---:|
| helmholtz-4d | lm | 7 | 1.9e-03 | 1.4e-03 to 2.1e-03 | 3 |
| helmholtz-4d | adam-forward | 8 | 1.0e+00 | 1.0e+00 to 1.0e+00 | 3 |
| helmholtz-4d | adam-forward | 37 | 2.0e-01 | 1.8e-01 to 2.2e-01 | 3 |
| helmholtz-4d | adam-autograd | 37 | 8.8e-01 | 8.1e-01 to 8.9e-01 | 3 |
| schrodinger-1d | lm | 10 | 2.4e-03 | 2.3e-03 to 2.6e-03 | 3 |
| schrodinger-1d | adam-forward | 10 | 6.1e-01 | 5.9e-01 to 6.3e-01 | 3 |
| schrodinger-1d | adam-forward | 48 | 2.3e-01 | 2.2e-01 to 2.9e-01 | 3 |
| schrodinger-1d | adam-autograd | 49 | 3.1e-01 | 2.5e-01 to 3.2e-01 | 3 |
| schrodinger-2d | lm | 30 | 1.9e-02 | n/a | 1 |
| schrodinger-2d | adam-forward | 31 | 1.0e+00 | n/a | 1 |
| schrodinger-2d | adam-forward | 151 | 4.7e-01 | n/a | 1 |
| schrodinger-2d | adam-autograd | 151 | 7.6e-01 | n/a | 1 |
