#pragma once

#include <glad/glad.h>
#include <vector>
#include "../configuration.hpp"

//=================================================================================================================================
// STEADY METHOD OF MANUFACTURED SOLUTIONS (laminar, constant rho and mu, all six faces no-slip walls)
//
// Grid, domain (WIDTH, HEIGHT, DEPTH = Lx, Ly, Lz), rho and mu come from the solver's configuration, so the evaluator and the solver
// can never disagree on them. Only the two amplitudes A and P0 are MMS specific.
//
// Normalised coordinates  X = x / Lx,  Y = y / Ly,  Z = z / Lz  (origin at the outer corner of cell (0, 0, 0)).
// Quartic  q(s) = s^2 (1 - s)^2:  q' = 2 s (1 - s)(1 - 2 s),  q'' = 12 s^2 - 12 s + 2,  q''' = 24 s - 12;  q = q' = 0 at s = 0, 1.
//
//     Phi = q(X) q(Y) q(Z)
//
// VELOCITY = curl of the vector potential  Psi = A (Phi, Phi, Phi):
//
//     u = A (Phi_y - Phi_z)          v = A (Phi_z - Phi_x)          w = A (Phi_x - Phi_y)
//
//   (component i:  u_i = A (d_{i+1} Phi - d_{i+2} Phi), indices cyclic,  d_x = (1 / Lx) d/dX  etc.)
//
//   * div(u) = A [ (Phi_xy - Phi_xz) + (Phi_yz - Phi_yx) + (Phi_zx - Phi_zy) ] = 0  exactly.
//   * Every term of every component carries q or q' of each wall-normal coordinate, so u = v = w = 0 on all six walls (no-slip AND
//     no-penetration).
//   * All three components and all nine velocity gradients are non-zero, so every advection, diffusion and pressure term of the
//     three momentum equations is exercised (w = 0 would leave the w equation with nothing but the pressure gradient).
//     A non-zero w forces u and v to change as well: with u, v fixed, w_z = -(u_x + v_y) = 0 and the z walls force w = 0.
//   * u + v + w = 0 identically (the velocity is always normal to (1, 1, 1)); harmless for verification, all components still
//     differ in shape and live at different staggered locations.
//   * |u_i| <= ~1.5e-3 A / L  (max q = 1/16, max |q'| = 0.19245).
//
// PRESSURE  p = P0 sin(2 pi X) sin(2 pi Y) sin(2 pi Z)
//
// Steady momentum   rho (u . grad) u + grad(p) - mu lap(u) = f :
//
//     f_i = rho sum_j u_j d_j u_i  +  d_i p  -  mu lap(u_i)
//
//     d_j u_i  = A (d_j d_{i+1} Phi - d_j d_{i+2} Phi)
//     lap(u_i) = A sum_j (d_j d_j d_{i+1} Phi - d_j d_j d_{i+2} Phi)          (up to q''' per direction)
//
// The solver's momentum equations are volume integrated, so the source of a face DOF is  S = f(face centre) * V  (midpoint rule,
// V = dx dy dz for every staggered CV). Wall-normal DOFs (pure Dirichlet rows) get S = 0.
//
// Everything on the CPU is double precision; the GPU buffers are float.
//=================================================================================================================================

// Interior DOFs only (wall-normal DOFs are 0 in both fields). Uniform grid: every CV has the same volume, so the volume-weighted
// L2 norm is the plain RMS over the DOFs.
struct MMS_norms
{
    double L2 = 0.0;
    double Linf = 0.0;
};

struct MMS_error_report
{
    double h = 0.0;         // largest cell spacing, the refinement parameter of the order estimate

    MMS_norms u;
    MMS_norms v;
    MMS_norms w;
    MMS_norms p;            // after removing the mean of BOTH pressures (pure Neumann null space)
};

class MMS_evaluator
{
    public:
        // throws std::invalid_argument if the grid / domain / fluid of `config` is not usable or A, P0 are not finite
        MMS_evaluator(const configuration &config, double streamfunction_amplitude, double pressure_amplitude);
        ~MMS_evaluator();

        MMS_evaluator(const MMS_evaluator &) = delete;
        MMS_evaluator &operator=(const MMS_evaluator &) = delete;

        // volume-integrated sources S = f(face centre) * V in the u / v / w layouts (created by the constructor)
        GLuint source_u() const { return sources[0]; }
        GLuint source_v() const { return sources[1]; }
        GLuint source_w() const { return sources[2]; }

        // writes the exact solution, sampled at the DOF locations, into existing u / v / w / p buffers (optional initial condition)
        void write_exact_solution(GLuint u_field, GLuint v_field, GLuint w_field, GLuint pressure_field) const;

        // reads the fields back and compares them with the exact solution (double precision, pressure means removed)
        MMS_error_report compute_errors(GLuint u_field, GLuint v_field, GLuint w_field, GLuint pressure_field) const;

        void print_report(const MMS_error_report &report) const;

        // observed order between consecutive reports (coarse -> fine):  log(e_coarse / e_fine) / log(h_coarse / h_fine)
        static void print_observed_orders(const std::vector<MMS_error_report> &reports);

    private:
        double amplitude;           // A
        double pressure_amplitude;  // P0
        double density;
        double viscosity;

        int cells[3];               // Nx, Ny, Nz
        double length[3];           // Lx, Ly, Lz
        double spacing[3];          // dx, dy, dz

        GLuint sources[3] = { 0, 0, 0 };

        // q, q', q'', q''' of the three normalised coordinates:  shapes[direction][order]
        static void quartic_shapes(double X, double Y, double Z, double shapes[3][4]);

        // derivative of Phi along up to three directions (0 = x, 1 = y, 2 = z, -1 = none), physical units
        double phi_derivative(const double shapes[3][4], int d1, int d2, int d3) const;

        double exact_velocity(int component, double X, double Y, double Z) const;
        double exact_pressure(double X, double Y, double Z) const;
        double exact_forcing(int component, double X, double Y, double Z) const;

        // number of DOFs of a velocity component (0 = u, 1 = v, 2 = w) and of the pressure
        size_t velocity_count(int component) const;
        size_t pressure_count() const;

        // calls visit(index, X, Y, Z) for every INTERIOR DOF of velocity component `component` (wall-normal DOFs skipped)
        template <typename Visitor>
        void for_each_interior_face(int component, Visitor visit) const;

        static std::vector<float> read_buffer(GLuint buffer, size_t count);
        static void write_buffer(GLuint buffer, const std::vector<float> &data);
};
