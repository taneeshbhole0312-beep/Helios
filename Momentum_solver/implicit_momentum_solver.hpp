#pragma once

#include <glad/glad.h>
#include <vector>

#include "transport_assembler.hpp"
#include "../Generic_multigrid/generic_multigrid.hpp"

// Linear solve results of u, v, w (in that order)
struct momentum_solve_report
{
    int status[3] = {};
    float rms_residual[3] = {};
};

//=================================================================================================================================
// IMPLICIT MOMENTUM SOLVER: the u, v, w equations
//
//   time + advection + div(mu_eff grad u) + wall shear = -grad(p) V + S
//
// Usable on its own (laminar: mu_eff = mu everywhere) or with a turbulence model.
// COUPLING: mu_eff is the ONLY thing a turbulence model writes here. This class knows nothing about k, epsilon or omega.
// Walls: turbulence.laminar_walls (pure no-slip) or Spalding, from the simulation parameter block.
//=================================================================================================================================
class ImplicitMomentumSolver
{
    private:
        TransportAssembler &transport;
        const MultigridHierarchy &hierarchy;
        ShaderManager &shadermanager;
        common_stencil &coefficients_stencil;       // the shared one of the transport assembler

        // velocity of the START of the nonlinear iteration: filled by store_nonlinear_iterate()
        GLuint previous_iterate_u;
        GLuint previous_iterate_v;
        GLuint previous_iterate_w;

        std::vector <GLuint> u_vel_hierarchy;       // COARSE levels only: element [k] is level k + 1
        std::vector <GLuint> v_vel_hierarchy;
        std::vector <GLuint> w_vel_hierarchy;

        GLuint create_SSBO(const std::vector<float> &data);

        // one staggered component, hierarchy level fine_level -> fine_level + 1
        void restrict_component(LinearSystem &linear_system, int fine_level, GLuint fine_field, GLuint coarse_field);

        // FINE LEVEL
        void add_viscosity_contribution_momentum(LinearSystem &linear_system_momentum);

        // MOMENTUM WALL FUNCTION (Spalding, implicit: aP += rho u_tau^2 A / |U_t|), fine and coarse. turbulence.spalding_wall_smoothness and
        // turbulence.laminar_walls (pure laminar no-slip term, Spalding never evaluated) come from the simulation parameter block.
        void add_wall_function_contribution_momentum(LinearSystem &linear_system_momentum);

        // INCREMENTAL PRESSURE CORRECTION: RHS -= grad(p) V on the interior faces of the momentum system (fine level only;
        // the coarse levels solve residual equations and never see the RHS)
        void add_pressure_gradient_contribution(LinearSystem &linear_system_momentum, GLuint pressure);

        // RHS += S: a volume-integrated momentum source in the layout of the system (Kernels/add_scaled_field.comp), 0 = none
        void add_momentum_source(LinearSystem &linear_system_momentum, GLuint momentum_source);

        // COARSE LEVELS
        void add_viscosity_contribution_momentum(int level_index, StencilOperator &coefficients_at_coarse_level, fieldTopology topology, GLuint &mu_eff_at_coarse_level, Levels_info &level_info);
        void add_wall_function_contribution_momentum(int level_index, StencilOperator &coefficients_at_coarse_level, fieldTopology topology, const staggered_vector_field &velocity_at_coarse_level, Levels_info &level_info);

        // the complete system (all levels) of ONE component into the shared stencil
        void construct_momentum_equation(GLuint pressure, LinearSystem &momentum_component_system, GLuint momentum_source);
        void build_momentum_coefficients_hierarchy(LinearSystem &momentum_component_system);

    public:
        LinearSystem u_system;
        LinearSystem v_system;
        LinearSystem w_system;

        GLuint mu_eff;                              // cell centred, starts as the laminar viscosity
        std::vector <GLuint> mu_eff_hierarchy;      // COARSE levels only: element [k] is level k + 1

    private:
        Generic_multigrid u_solver;
        Generic_multigrid v_solver;
        Generic_multigrid w_solver;

    public:
        explicit ImplicitMomentumSolver(TransportAssembler &transport_in);

        ImplicitMomentumSolver(const ImplicitMomentumSolver &) = delete;
        ImplicitMomentumSolver &operator=(const ImplicitMomentumSolver &) = delete;

        // live velocity / velocity stored by store_nonlinear_iterate() / velocity restricted by restrict_vels() ([0] = level 1)
        staggered_vector_field velocity() const { return { u_system.field.data, v_system.field.data, w_system.field.data }; }
        staggered_vector_field previous_iterate_velocity() const { return { previous_iterate_u, previous_iterate_v, previous_iterate_w }; }
        staggered_vector_field restricted_velocity(int coarse_level) const { return { u_vel_hierarchy[coarse_level], v_vel_hierarchy[coarse_level], w_vel_hierarchy[coarse_level] }; }

        // RESTRICT ALL THE WAY TO THE LAST LEVEL
        void restrict_vels(const staggered_vector_field &source);
        void restrict_mu_eff();

        // time history of u, v, w (see LinearSystem)
        void seed_time_history();
        void save_previous_time_step();

        // MOMENTUM PREDICTOR: assembles and solves u, v, w one after another (configuration::momentum_solver_tolerances).
        // All three use the velocity of the last store_nonlinear_iterate() as the lagged velocity.
        // pressure        = the accumulated pressure p (incompressible_flow::pressure): -grad(p) V goes on the RHS
        // momentum_source = optional volume-integrated source (e.g. the MMS forcing): RHS += S
        // report          = optional: solver status and RMS residuals (costs one residual evaluation per component)
        void solve_momentum_predictor(GLuint pressure, const staggered_vector_field &momentum_source = {}, momentum_solve_report *report = nullptr);

        // NONLINEAR CONVERGENCE (iterates of the SAME time step)
        void store_nonlinear_iterate();             // GPU -> GPU copy of u, v, w

        // sqrt( sum over u, v, w of (new - old)^2 / sum over u, v, w of new^2 ),  old = last store_nonlinear_iterate()
        float calculate_nonlinear_convergence();

        // the two halves of the function above, for a solver that adds its own fields to the same transfer:
        // reduction slots 0..2 = sum (new - old)^2 and 5..7 = sum new^2 of u, v, w
        void reduce_velocity_changes();
        static double combined_velocity_change(const float (&sums)[TransportAssembler::reduction_slot_count]);
};
