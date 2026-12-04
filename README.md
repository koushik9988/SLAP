<p align="center">
  <img src="docs/logo.gif" width="600" alt="SLAP logo: the letters S L A P as hot plates, heat diffusing outwards">
</p>


# SLAP - Simple Linear Algebra Programme

A small, header-only C++ library for dense and sparse linear algebra, along with a handful of linear solvers. I wrote it to understand how solvers such as CG, PCG, and GMRES actually work, and later used it in my PIC code, ehPIC\_mcc. It is not intended to outperform Eigen or LAPACK. Rather, it is a small, readable library that grew out of a need I encountered while developing our PIC code.

```
#include "slap.h"   // this is the only header to be included
```

## Layout

```
.
├── include/      all the headers (slap.h, linalg.h, solvers.h, sparse.h, function.h)
├── example/      physics examples, also used as tests
├── CMakeLists.txt
└── README.md
```

## What each header contains or do

| File | What it does |
| --- | --- |
| `linalg.h` | `vec<T>` and `Matrix<T>` classes (dense), operators, OpenMP loops |
| `solvers.h` | CG, preconditioned CG, GMRES, Thomas (tridiagonal), Gauss elimination, upper-triangular solver |
| `sparse.h` | CSR sparse matrix, COO - CSR, dense - sparse, sparse mat-vec |
| `function.h` | helpers functions: `transpose`, `slice`, `flatten`, `unflatten`, `symmetrycheck`, ... |
| `slap.h` | umbrella header, includes everything |
| `examples/` | small physics problems that double as tests |

## Build

You need OpenMP because `linalg.h` includes `<omp.h>`.

```
g++ -std=c++17 -O2 -fopenmp -Iinclude my_program.cpp -o my_program
```

or use CMake:

```
cmake ..
cmake --build .
```

## Usage

### Vectors and matrices

Type aliases exist: `vecd`/`vecf`/`veci` and `Matrixd`/`Matrixf`/`Matrixi` (double, float, int).

```
vecd b(3);           // size 3, zero-initialised
b(0) = 1.0;          // element access uses round brackets, bounds-checked for vec
b.set(2.0);          // fill everything with 2.0
double n = b.norm(); // 2-norm
double d = b * b;    // vec * vec is the dot product
vecd c = b * 3.0;    // scale (note: vec * scalar, not scalar * vec)
vecd s = b + c;      // also -, +=, /, /=

Matrixd A(3, 3);     // zero-initialised
A(0, 0) = 4.0;       // NOT bounds-checked
vecd y = A * b;      // mat-vec
Matrixd C = A * A;   // mat-mat
A.display();         // prints it
```

### Solving Ax = b

All iterative solvers take an **initial guess** **`x`**, update it, and also return it. Start with a zero vector . Tolerance is on the **absolute** residual norm `|b - Ax|`.

```
vecd x(n);                                   // initial guess = 0
cg(A, x, b, /*max_iter*/ 1000, /*tol*/ 1e-10);
```

| Function | Matrix | Use when |
| --- | --- | --- |
| `cg(A, x, b, max_iter, tol)` | dense, symmetric | SPD systems. Throws `std::invalid_argument` if `A` is not symmetric |
| `pcg(A, x, b, max_iter, tol)` | dense, SPD | same, with a Jacobi (diagonal) preconditioner |
| `cg_sparse(S, x, b, max_iter, tol)` | `SparseMatrix` | big SPD systems (no symmetry check here) |
| `gmres(A, x, b, max_iter, tol, restart)` | dense, any | non-symmetric systems |
| `gmres_sparse(S, x, b, max_iter, tol, restart)` | `SparseMatrix` | same, sparse |
| `direct(a, b, c, d)` | tridiagonal | Thomas algorithm, O(n), 1D problems |
| `direct(rho, n)` | - | 1D Poisson, Dirichlet both ends (see below) |
| `direct(rhs, n, true)` | - | 1D Poisson, Dirichlet left / Neumann right |

- For `cg`/`cg_sparse`/`pcg` the iteration count is capped at the system size, whatever `max_iter` you pass.
- For `gmres`, `max_iter` counts **restarts** (outer loops), each one doing up to `restart` Arnoldi steps. Default `restart = 30`. Bigger restart = more memory (it stores an `n × (restart+1)` basis matrix).
- `pcg` builds a dense diagonal matrix internally, so it isn't memory-friendly for large `n`. .

### Tridiagonal systems

`direct(a, b, c, d)` solves a general tridiagonal system:

```
a[i] x[i-1] + b[i] x[i] + c[i] x[i+1] = d[i]
```

`a[0]` and `c[n-1]` are never used. Your input vectors are not modified.

`direct(rho, n)` is a shortcut for the 1D Poisson stencil `phi[i-1] - 2 phi[i] + phi[i+1] = rho[i]` with `rho[0]` and `rho[n-1]` read as the *boundary values* of phi. So you need to put the `-dx²·charge` factor in yourself. See `example/01_poisson_1d.cpp`.

`direct(rhs, n, true)` is the same but the last point is a Neumann boundary (ghost cell trick); set `rhs[n-1] = -dx²·rho - 2·dx·g` where `g = dphi/dx` at the end.

### Sparse matrices (CSR)

Build from triplets (row, col, value):

```
vec<Tripletd> t(5);                  // 5 entries
t(0) = Tripletd(0, 0,  4.0);
t(1) = Tripletd(0, 1, -1.0);
// ...
SparseMatrixd S = CooToSparse(t, nrows, ncols);

vecd y = spMVmul(S, x);              // sparse mat-vec (OpenMP parallel)
```

Or convert from dense and back:

```
SparseMatrixd S = DenseToSparse(A);
Matrixd       B = SparseToDense(S);
```

### Helpers (`function.h`)

```
Matrixd At = transpose(A);
bool sym   = symmetrycheck(A);
vecd   v   = slice(x, 2, 5);              // elements 2,3,4
Matrixd Sub = slice(A, 0, 2, 1, 3);       // rows 0-1, cols 1-2
vecd   f   = flatten(A);                  // row-major
Matrixd M  = unflatten(f, rows, cols);
```
