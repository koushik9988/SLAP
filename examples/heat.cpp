// 2D transient heat conduction in a square plate:  dT/dt = alpha * laplacian(T)
//
// Plate starts at T = 0. Each edge is held at its own fixed temperature (set below).
//
// Implicit (backward) Euler: the new temperature appears on both sides,
//      (T_new - T_old)/dt = alpha * laplacian(T_new)
// so every time step is a linear system  A * T_new = b  that slap's cg_sparse solves:
//      A = I - r*L,   b = T_old + boundary,   r = alpha*dt/h^2
// A is symmetric positive definite and only has 5 non-zeros per row -> sparse cg.
#include <iostream>
#include <cmath>
#include "slap.h"

using namespace slap;

int main()
{
    int nx = 1000;
    int ny = 1000;
    int n = nx * ny;
    double alpha = 1.0;

    double Ttop    =  100.0;
    double Tbottom = -100.0;
    double Tleft   = 50.0;
    double Tright  = -20.0;

    double h = 1.0 / (nx + 1);
    double dt = 0.01;
    double r = alpha * dt / (h * h);

    // number of non-zeros: diagonal + 4 neighbours, minus the missing ones at the edges
    int nnz = n + 4 * nx * (nx - 1);
    vec<Tripletd> trip(nnz);

    int t = 0;
    for (int i = 0; i < n; ++i)
    {
        int row = i / nx;
        int col = i % nx;

        trip(t++) = Tripletd(i, i, 1 + 4 * r);
        if (col > 0)      trip(t++) = Tripletd(i, i - 1,  -r);
        if (col < nx - 1) trip(t++) = Tripletd(i, i + 1,  -r);
        if (row > 0)      trip(t++) = Tripletd(i, i - nx, -r);
        if (row < ny - 1) trip(t++) = Tripletd(i, i + nx, -r);
    }
    SparseMatrixd A = CooToSparse(trip, n, n);

    vec<double> bc(n);
    for (int j = 0; j < nx; ++j)
    {
        bc(j)                += r * Tbottom;    // bottom row (row 0)
        bc((ny - 1) * nx + j) += r * Ttop;      // top row
    }
    for (int i = 0; i < ny; ++i)
    {
        bc(i * nx)           += r * Tleft;      // first column
        bc(i * nx + nx - 1)  += r * Tright;     // last column
    }

    vec<double> T(n);      // starts at 0
    vec<double> b(n);

    // march in time
    for (int step = 0; step < 1; ++step)
    {
        for (int k = 0; k < n; ++k) b(k) = T(k) + bc(k);

        cg_sparse(A, T, b, 1000, 1e-10);     // T is the initial guess and gets overwritten
    }

    // heatmap (done by ai), colours scaled between the coldest and hottest wall
    double Tmin = std::min(std::min(Ttop, Tbottom), std::min(Tleft, Tright));
    double Tmax = std::max(std::max(Ttop, Tbottom), std::max(Tleft, Tright));
    int colors[] = {17, 18, 19, 20, 21, 27, 33, 39, 45, 51, 50, 49, 48, 47, 46,
                82, 118, 154, 190, 226, 220, 214, 208, 202, 196};
    int nc = sizeof(colors) / sizeof(colors[0]);     // number of colours = 25
    //int k = (int)((T(i * nx + j) - Tmin) / (Tmax - Tmin) * (nc - 1));  
    for (int i = ny - 1; i >= 0; --i)
    {
        for (int j = 0; j < nx; ++j)
        {
            //int k = (int)((T(i * nx + j) - Tmin) / (Tmax - Tmin) * 9);
            int k = (int)((T(i * nx + j) - Tmin) / (Tmax - Tmin) * (nc - 1)); 
            std::cout << "\033[48;5;" << colors[k] << "m  ";
        }
        std::cout << "\033[0m\n";
    }

    return 0;
}
