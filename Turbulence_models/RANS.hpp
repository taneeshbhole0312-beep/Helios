#pragma once

#include <functional>

#include "k_TurbulenceModels.hpp"
#include "../configuration.hpp"
#include "../Debuggers/debuggers.hpp"
#include "../Generic_multigrid/generic_multigrid.hpp"
#include "../Incompressible_flow/incompressible_flow.hpp"
#include "../Linear_systems/multigrid_hierarchy.hpp"
#include "../Momentum_solver/implicit_momentum_solver.hpp"
#include "../Momentum_solver/transport_assembler.hpp"
#include "../sim add-ons/add_on.hpp"

//=================================================================================================================================
// RANS: couples the momentum solver, the pressure correction and a two-equation turbulence model
//
// One nonlinear iteration (repeated until every field settles, then the next time step):
//
//   momentum predictor (u, v, w)  ->  pressure correction  ->  k  ->  epsilon / omega  ->  mu_eff
//
// The loop is the SAME for every model. What differs is one row of the model table in RANS.cpp: adding a step to a model means
// editing its row, never an if in the loop.
//=================================================================================================================================
class RANS
{
    public:
        // after every time step, before the simulated time advances: live velocity, debuggers, time at the START of the step
        using time_step_hook = std::function<void(const staggered_vector_field &velocity, debuggers &debug, double total_time)>;

        // config is referenced, not copied: it has to outlive this object
        RANS(configuration &config_in, ShaderManager &shadermanager_in, eddy_viscosity_model model_in);

        // the members keep references to each other
        RANS(const RANS &) = delete;
        RANS &operator=(const RANS &) = delete;

        // Shear layer initial condition, then time steps of dt_max until simulation_needed_time.
        // Returns false if the turbulence fields could not be initialised (nothing is run).
        bool run(const turbulence_settings &turbulence, add_ons &addons, const time_step_hook &time_step_done = {});

    private:
        using turbulence_equations = k_TurbulenceModels::destruction_variable;

        // everything one model does differently in the loop
        struct model_description
        {
            const char *name;                                       // output file names
            bool (turbulence_equations::*initialize_fields)();      // k, epsilon / omega, mu_eff
            void (turbulence_equations::*before_k_equation)();      // k and epsilon / omega are already restricted
            void (turbulence_equations::*after_linear_solve)();     // after the k solve AND after the epsilon / omega solve
            void (turbulence_equations::*update_mu_eff)();
        };

        static const model_description model_table[];               // indexed by eddy_viscosity_model

        configuration &config;
        ShaderManager &shadermanager;
        const eddy_viscosity_model model;
        const model_description &model_steps;

        MultigridHierarchy hierarchy;                               // level geometry of every system below
        TransportAssembler transport;
        ImplicitMomentumSolver momentum;

        incompressible_flow incompressibility;
        incompressible_flow::specialized_pressure_Multigrid pressure_solver;

        k_TurbulenceModels k_model;
        turbulence_equations destruction_variable_model;
        Generic_multigrid k_solver;
        Generic_multigrid destruction_variable_solver;

        debuggers debug;

        void upload_simulation_parameters(const turbulence_settings &turbulence);
        void seed_time_history();
        void save_previous_time_step();

        // one pass of the loop in the class comment, returns calculate_nonlinear_convergence(). Residuals go into add_on_state
        float solve_nonlinear_iteration(add_on_context &add_on_state);

        // solves the system that is in the shared stencil right now, returns its RMS residual
        float solve_turbulence_equation(Generic_multigrid &solver, const char *equation_name);

        // copies the current u, v, w, k, epsilon / omega into the previous-iterate buffers (GPU -> GPU)
        void store_nonlinear_iterate();

        // max over (u, v, w combined), k, epsilon / omega of  sqrt( sum((new - old)^2) / sum(new^2) ),  old = last store_nonlinear_iterate()
        float calculate_nonlinear_convergence();
};
