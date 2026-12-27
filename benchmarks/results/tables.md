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
| 2 | 5.6 / 11 | 9.1 / 15 | 13.8 / 14 | 12.8 / 14 |
| 4 | 5.6 / 17 | 15.5 / 27 | 13.8 / 23 | 12.9 / 23 |
| 8 | 5.6 / 27 | 28.2 / 50 | 13.8 / 42 | 12.8 / 41 |
| 16 | 5.6 / 47 | 54.3 / 98 | 13.7 / 78 | 12.8 / 77 |
| 32 | 5.5 / 91 | 107.0 / 196 | 13.7 / 153 | 12.8 / 149 |

**CUDA, N = 1024, evaluate** (ms / peak MiB)

| d | fltorch | double autograd | torch.func hessian | torch.func jvp of grad |
|---:|---:|---:|---:|---:|
| 2 | 2.3 / 4 | 3.0 / 4 | 6.4 / 6 | 5.8 / 8 |
| 4 | 2.2 / 6 | 4.9 / 4 | 6.3 / 10 | 5.8 / 13 |
| 8 | 2.2 / 8 | 8.8 / 4 | 6.3 / 18 | 5.8 / 23 |
| 16 | 2.2 / 15 | 16.6 / 4 | 6.3 / 35 | 5.8 / 43 |
| 32 | 2.2 / 30 | 32.5 / 4 | 6.3 / 70 | 5.8 / 83 |

**CUDA, N = 16384, train** (ms / peak MiB)

| d | fltorch | double autograd | torch.func hessian | torch.func jvp of grad |
|---:|---:|---:|---:|---:|
| 2 | 7.3 / 181 | 9.7 / 245 | 13.6 / 228 | 12.9 / 228 |
| 4 | 9.7 / 262 | 17.0 / 430 | 16.1 / 373 | 15.4 / 372 |
| 8 | 14.5 / 426 | 31.5 / 804 | 22.3 / 664 | 22.5 / 660 |
| 16 | 24.2 / 759 | 60.6 / 1563 | 39.2 / 1252 | 39.4 / 1236 |
| 32 | 43.9 / 1450 | 119.5 / 3130 | 74.2 / 2452 | 74.0 / 2388 |

**CUDA, N = 16384, evaluate** (ms / peak MiB)

| d | fltorch | double autograd | torch.func hessian | torch.func jvp of grad |
|---:|---:|---:|---:|---:|
| 2 | 2.7 / 57 | 3.0 / 60 | 6.3 / 96 | 5.7 / 124 |
| 4 | 3.5 / 82 | 4.9 / 60 | 6.4 / 161 | 6.1 / 204 |
| 8 | 5.2 / 134 | 8.7 / 61 | 8.2 / 293 | 8.1 / 365 |
| 16 | 8.7 / 243 | 16.4 / 61 | 14.3 / 561 | 14.1 / 685 |
| 32 | 15.8 / 486 | 31.6 / 62 | 26.9 / 1122 | 26.7 / 1326 |

**LM step** (ms)

| device | P | N | Jacobian | P x P solve | Woodbury solve |
|---|---:|---:|---:|---:|---:|
| CPU | 641 | 512 | 4.1 | 3.6 | 2.3 |
| CPU | 2305 | 512 | 6.4 | 57.0 | 5.8 |
| CPU | 4993 | 512 | 10.0 | 357.0 | 12.1 |
| CPU | 8705 | 512 | 14.8 | 1525.4 | 32.4 |
| CUDA | 641 | 512 | 6.1 | 4.7 | 3.8 |
| CUDA | 2305 | 512 | 6.1 | 40.2 | 6.8 |
| CUDA | 4993 | 512 | 6.1 | 232.8 | 11.9 |
| CUDA | 8705 | 512 | 6.0 | 961.6 | 19.1 |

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
