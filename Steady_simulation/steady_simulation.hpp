#pragma once

#include "../configuration.hpp"
#include "../Linear_systems/multigrid_hierarchy.hpp"
#include "../Turbulence_models/RANS.hpp"
#include "../Generic_multigrid/generic_multigrid.hpp"
#include "../Incompressible_flow/incompressible_flow.hpp"
#include "../Debuggers/debuggers.hpp"
#include "../sim add-ons/add_on.hpp"

//=================================================================================================================================
// STEADY LAMINAR INCOMPRESSIBLE SOLVER (pseudo-transient continuation)
//
// Marches   rho du/dtau + rho (u . grad) u = -grad(p) + div(mu grad u) + S / V   in pseudo time until du/dtau ~ 0 and dp/dtau ~ 0.
// One pseudo step = one predictor / corrector pass:
//
//   save pseudo-time history (u, v, w)
//   store_nonlinear_iterate()                      lagged velocities u^k (advection, deferred correction)
//   for u, v, w:  construct (time + advection + viscosity + laminar walls - grad(p^k) V + S)  ->  multigrid solve
//   divergence -> phi solve -> projection -> p += phi     (incremental pressure correction, dt_p of the pseudo-time scheme)
//
// A fixed point has phi = 0 and u^(k+1) = u^k, i.e. it satisfies the discrete steady momentum and continuity equations, independently
// of dtau.
//
// Settings from the configuration: grid, domain, rho, mu, advection scheme / limiter, momentum and pressure solver tolerances,
// pseudo_dt, pseudo_time_scheme, max_pseudo_steps, steady_check_interval, steady_velocity / pressure_change_tolerance.
//
// HISTORY SEPARATION: this object owns a copy of the configuration whose temporal_scheme is the PSEUDO-time scheme, and its own RANS /
// LinearSystems / pressure buffers. The pseudo-time history lives only in those LinearSystems.
//
// Walls: always the laminar no-slip term (turbulence.laminar_walls = 1 in the parameter block; no turbulence model here, so a wall
// function would be wrong).
//
// TEMP (agreed): RANS is used only as the momentum assembler / kernel caller (its mu_eff stays mu, no turbulence model touches it).
// It is meant to move into a dedicated momentum class later.
//=================================================================================================================================
class SteadySimulation
{
    private:
        configuration config;                       // own copy, temporal_scheme = pseudo_time_scheme
        ShaderManager &shadermanager;

        MultigridHierarchy hierarchy;
        RANS momentum;

        Generic_multigrid u_solver;
        Generic_multigrid v_solver;
        Generic_multigrid w_solver;

        incompressible_flow incompressibility;
        incompressible_flow::specialized_pressure_Multigrid pressure_solver;

        debuggers debug;

        // validates the steady settings of base_config and returns it with temporal_scheme = pseudo_time_scheme
        static configuration make_pseudo_time_configuration(const configuration &base_config);

        // || phi - mean(phi) || / || p - mean(p) ||   (CPU, double)
        double relative_pressure_change() const;

    public:
        // throws std::invalid_argument naming every steady setting of base_config that is unset or invalid
        SteadySimulation(const configuration &base_config, ShaderManager &shadermanager_in);

        // RANS keeps a reference to `config`: never copy or move this object
        SteadySimulation(const SteadySimulation &) = delete;
        SteadySimulation &operator=(const SteadySimulation &) = delete;

        // Starts from whatever is in the fields (0 after construction, or an initial condition written into the getters' buffers):
        // projects that velocity once (not accumulated into p), seeds the pseudo-time history, then marches until both steady
        // criteria hold at a check or max_pseudo_steps. The sources are volume-integrated (same layouts as u, v, w), 0 = none.
        // addons (optional): run_start, then nonlinear_iteration_end + time_step_end after every pseudo step, run_end.
        // Returns true if the steady criterion was met.
        bool run_to_steady_state(GLuint source_u = 0, GLuint source_v = 0, GLuint source_w = 0, add_ons *addons = nullptr);

        GLuint u_field() const { return momentum.u_system.field.data; }
        GLuint v_field() const { return momentum.v_system.field.data; }
        GLuint w_field() const { return momentum.w_system.field.data; }
        GLuint pressure_field() const { return incompressibility.pressure; }
};
