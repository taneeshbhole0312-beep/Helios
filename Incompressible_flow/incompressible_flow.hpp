#pragma once

#include <glad/glad.h>
#include <vector>
#include "../shader_manager/shader_manager.hpp"
#include "../Linear_systems/multigrid_hierarchy.hpp"
#include "../configuration.hpp"
#include <Cmath>
#include <iostream>

//=================================================================================================================================
// INCREMENTAL PRESSURE CORRECTION (shared by every simulation)
//
//   pressure             p    : the accumulated pressure. The momentum predictor sees -grad(p) (implicit solvers: on the RHS through
//                               RANS::construct_*_momentum_equation; explicit solver: subtract_pressure_gradient()).
//   pressure_correction  phi  : the unknown of the Poisson solve, initial guess 0 every solve.
//
// One correction:
//   divergence_cal(u*)                        div(u*)
//   solve_pressure_system(...)                lap(phi) = rho / dt_p div(u*)          (homogeneous Neumann, phi = 0 initial guess)
//   projection with phi                       u = u* - (dt_p / rho) grad(phi)        (wall-normal faces reset to 0)
//   p += phi                                  (Kernels/add_scaled_field.comp)
// incremental_pressure_correction() runs the four in this order. rho = fluid.density and dt_p = solver.projection_dt are read from
// the simulation parameter block (ShaderManager::parameters): the caller sets projection_dt (pressure_projection_dt() for the implicit
// solvers, the stage dt for the explicit solver) and uploads it BEFORE calling.
//=================================================================================================================================
class incompressible_flow
{
    private:

        int cells_x;
        int cells_y;
        int cells_z;

        float cell_side_x;
        float cell_side_y;
        float cell_side_z;

        ShaderManager &shadermanager;

        GLuint create_SSBO(const std::vector<float>& data);

        // vx -= (solver.projection_dt / fluid.density) d(scalar)/dx on the interior faces, every wall-normal face reset to 0  (projectionX/Y/Z.comp)
        void apply_scalar_gradient(GLuint scalar_field, GLuint vx_grid, GLuint vy_grid, GLuint vz_grid);

        // p = p + phi  (Kernels/add_scaled_field.comp, scale 1)
        void accumulate_pressure_correction();

        public:
        GLuint pressure;                // accumulated pressure p
        GLuint pressure_correction;     // correction phi = p^(k+1) - p^k, unknown of the pressure multigrid
        GLuint divergence;
        incompressible_flow(int cells_x_in, int cells_y_in, int cells_z_in, float cell_side_x_in, float cell_side_y_in, float cell_side_z_in, ShaderManager &shadermanager);

        class specialized_pressure_Multigrid
        {
            private:

            std::vector<GLuint> levels_RHS_SSBOs_arr;
            std::vector<GLuint> levels_correction_SSBOs_arr;
            std::vector<GLuint> levels_residual_SSBOs_arr;
            std::vector<GLuint> pressure_residual_L2_reductions_SSBOs_arr;

            const MultigridHierarchy &hierarchy;     // shared level geometry; level 0 must be the grid of `outer`

            ShaderManager& shadermanager;
            incompressible_flow &outer;

            float calculate_error_l2_norm_pressure();

            // level transfers (generic kernels, CELL_CENTERED), dimensions from the hierarchy
            void restrict_residual(int fine_level);
            void prolongate_correction(int coarse_level, GLuint fine_target);

            public:

            specialized_pressure_Multigrid(const MultigridHierarchy &hierarchy_in, incompressible_flow &outer);

            void Multigrid_pressure_solve(int V_cycles_count);

            // solves lap(phi) = fluid.density / solver.projection_dt div  for outer.pressure_correction, starting from phi = 0
            void solve_pressure_system(float absolute_tolerance_of_error, float relative_tolerance_of_error, int stagnated_cycles_count_tolerance);
        };


        void divergence_cal(GLuint vx_grid, GLuint vy_grid, GLuint vz_grid);

        // u = u - (solver.projection_dt / fluid.density) grad(p): the pressure term of an EXPLICIT momentum predictor (the implicit solvers put -grad(p) V on the RHS)
        void subtract_pressure_gradient(GLuint vx_grid, GLuint vy_grid, GLuint vz_grid);

        // divergence -> phi solve -> projection with phi -> (p += phi if accumulate_into_pressure)
        // accumulate_into_pressure = false for the one-off projection of an initial velocity field: that phi is a projection potential,
        // not a pressure, and must not enter the momentum predictor.
        void incremental_pressure_correction(specialized_pressure_Multigrid &pressure_solver, const linear_solver_tolerances &tolerances, GLuint vx_grid, GLuint vy_grid, GLuint vz_grid, bool accumulate_into_pressure);

};
