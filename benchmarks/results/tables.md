**CPU, N = 1024, train** (ms / peak MiB)

| d | fltorch | double autograd | torch.func hessian | torch.func jvp of grad |
|---:|---:|---:|---:|---:|
| 2 | 6.1 / 11 | 7.5 / 15 | 12.8 / 14 | 11.9 / 14 |
| 4 | 7.4 / 16 | 13.4 / 27 | 14.9 / 23 | 13.9 / 23 |
| 8 | 10.3 / 27 | 24.9 / 50 | 21.9 / 42 | 21.3 / 41 |
| 16 | 19.9 / 47 | 48.3 / 97 | 43.7 / 78 | 40.5 / 77 |
| 32 | 39.4 / 91 | 97.4 / 192 | 91.1 / 153 | 86.1 / 149 |

**CPU, N = 1024, evaluate** (ms / peak MiB)

| d | fltorch | double autograd | torch.func hessian | torch.func jvp of grad |
|---:|---:|---:|---:|---:|
| 2 | 2.0 / 4 | 2.2 / 4 | 5.4 / 6 | 4.8 / 8 |
| 4 | 2.2 / 5 | 3.7 / 4 | 6.0 / 10 | 5.3 / 13 |
| 8 | 2.6 / 8 | 6.6 / 4 | 8.7 / 18 | 7.7 / 23 |
| 16 | 5.5 / 15 | 12.6 / 4 | 16.8 / 35 | 14.5 / 43 |
| 32 | 14.3 / 30 | 24.8 / 4 | 33.9 / 70 | 32.0 / 83 |

**CUDA, N = 1024, train** (ms / peak MiB)

| d | fltorch | double autograd | torch.func hessian | torch.func jvp of grad |
|---:|---:|---:|---:|---:|
| 2 | 6.3 / 11 | 10.1 / 15 | 15.3 / 14 | 13.9 / 14 |
| 4 | 6.0 / 17 | 16.7 / 27 | 15.2 / 23 | 14.0 / 23 |
| 8 | 5.9 / 26 | 30.7 / 50 | 15.1 / 42 | 14.6 / 41 |
| 16 | 6.4 / 47 | 62.5 / 98 | 16.4 / 78 | 15.1 / 77 |
| 32 | 6.1 / 90 | 119.2 / 196 | 15.1 / 153 | 14.4 / 149 |

**CUDA, N = 1024, evaluate** (ms / peak MiB)

| d | fltorch | double autograd | torch.func hessian | torch.func jvp of grad |
|---:|---:|---:|---:|---:|
| 2 | 2.4 / 3 | 3.2 / 4 | 7.1 / 6 | 6.4 / 8 |
| 4 | 2.4 / 5 | 5.2 / 4 | 7.0 / 10 | 6.4 / 13 |
| 8 | 2.5 / 7 | 10.1 / 4 | 7.2 / 18 | 6.8 / 23 |
| 16 | 2.4 / 11 | 18.1 / 4 | 7.1 / 35 | 7.0 / 43 |
| 32 | 2.4 / 23 | 36.3 / 4 | 7.8 / 70 | 6.8 / 83 |

**CUDA, N = 16384, train** (ms / peak MiB)

| d | fltorch | double autograd | torch.func hessian | torch.func jvp of grad |
|---:|---:|---:|---:|---:|
| 2 | 8.1 / 177 | 12.1 / 245 | 16.7 / 228 | 14.3 / 228 |
| 4 | 9.6 / 258 | 19.3 / 430 | 18.4 / 373 | 17.3 / 372 |
| 8 | 13.7 / 422 | 35.1 / 804 | 24.9 / 664 | 25.8 / 660 |
| 16 | 21.8 / 755 | 66.6 / 1563 | 43.6 / 1252 | 43.3 / 1236 |
| 32 | 37.7 / 1446 | 131.1 / 3130 | 79.5 / 2452 | 81.8 / 2388 |

**CUDA, N = 16384, evaluate** (ms / peak MiB)

| d | fltorch | double autograd | torch.func hessian | torch.func jvp of grad |
|---:|---:|---:|---:|---:|
| 2 | 2.4 / 53 | 3.2 / 60 | 7.0 / 96 | 6.7 / 124 |
| 4 | 3.0 / 70 | 5.6 / 60 | 7.1 / 161 | 6.6 / 204 |
| 8 | 4.3 / 106 | 10.0 / 61 | 9.7 / 293 | 9.2 / 365 |
| 16 | 6.6 / 183 | 19.1 / 61 | 16.1 / 561 | 15.6 / 685 |
| 32 | 11.1 / 362 | 34.5 / 62 | 29.6 / 1122 | 29.1 / 1326 |

**LM step** (ms)

| device | P | N | Jacobian | P x P solve | Woodbury solve |
|---|---:|---:|---:|---:|---:|
| CPU | 641 | 512 | 4.1 | 3.6 | 2.3 |
| CPU | 2305 | 512 | 6.4 | 57.0 | 5.8 |
| CPU | 4993 | 512 | 10.0 | 357.0 | 12.1 |
| CPU | 8705 | 512 | 14.8 | 1525.4 | 32.4 |
| CUDA | 641 | 512 | 6.7 | 4.7 | 4.0 |
| CUDA | 2305 | 512 | 6.8 | 11.3 | 7.3 |
| CUDA | 4993 | 512 | 6.8 | 31.4 | 6.5 |
| CUDA | 8705 | 512 | 6.5 | 90.2 | 7.6 |

**Chunked LM step, 1024 points per chunk** (ms / peak MiB)

| device | P | N | step | step_chunked |
|---|---:|---:|---:|---:|
| CUDA | 1249 | 4096 | 18 / 109 | 64 / 39 |
| CUDA | 2641 | 4096 | 31 / 210 | 189 / 161 |
| CUDA | 1249 | 16384 | 46 / 433 | 218 / 39 |
| CUDA | 2641 | 16384 | 81 / 839 | 673 / 161 |
| CUDA | 1249 | 32768 | 80 / 866 | 412 / 39 |
| CUDA | 2641 | 32768 | 144 / 1678 | 1337 / 161 |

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
