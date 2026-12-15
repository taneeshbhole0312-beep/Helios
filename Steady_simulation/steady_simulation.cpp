#include "steady_simulation.hpp"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

//---------------------------------------------------------------------------------------------------------------------------------
// construction
//---------------------------------------------------------------------------------------------------------------------------------

configuration SteadySimulation::make_pseudo_time_configuration(const configuration &base_config)
{
    std::ostringstream problems;

    auto require_positive = [&problems](double value, const char *name)
    {
        if (!std::isfinite(value) || value <= 0.0)
            problems << "  " << name << " must be set to a finite value > 0 (is " << value << ")\n";
    };

    require_positive(base_config.pseudo_dt, "pseudo_dt");
    require_positive(base_config.steady_velocity_change_tolerance, "steady_velocity_change_tolerance");
    require_positive(base_config.steady_pressure_change_tolerance, "steady_pressure_change_tolerance");
    require_positive(base_config.momentum_solver_tolerances.absolute, "momentum_solver_tolerances.absolute");
    require_positive(base_config.momentum_solver_tolerances.relative, "momentum_solver_tolerances.relative");
    require_positive(base_config.pressure_solver_tolerances.absolute, "pressure_solver_tolerances.absolute");
    require_positive(base_config.pressure_solver_tolerances.relative, "pressure_solver_tolerances.relative");

    if (base_config.max_pseudo_steps <= 0)
        problems << "  max_pseudo_steps must be > 0 (is " << base_config.max_pseudo_steps << ")\n";

    if (base_config.steady_check_interval <= 0)
        problems << "  steady_check_interval must be > 0 (is " << base_config.steady_check_interval << ")\n";

    const std::string text = problems.str();

    if (!text.empty())
        throw std::invalid_argument("Steady solver settings are not set:\n" + text);

    configuration pseudo_config = base_config;

    // The time kernel, the LinearSystem history buffers (BDF2 allocates pre_previous) and pressure_projection_dt() all read this
    // field, so all of them describe the PSEUDO-time discretisation of this object only.
    pseudo_config.temporal_scheme = base_config.pseudo_time_scheme;

    return pseudo_config;
}

SteadySimulation::SteadySimulation(const configuration &base_config, ShaderManager &shadermanager_in)
:   config(make_pseudo_time_configuration(base_config)),
    shadermanager(shadermanager_in),
    hierarchy(config.cells_x, config.cells_y, config.cells_z, config.WIDTH, config.HEIGHT, config.DEPTH, config.pressure_coarsest_grid),
    momentum(hierarchy, shadermanager_in, config),
    u_solver(shadermanager_in, momentum.u_system, momentum.coefficients_stencil),
    v_solver(shadermanager_in, momentum.v_system, momentum.coefficients_stencil),
    w_solver(shadermanager_in, momentum.w_system, momentum.coefficients_stencil),
    incompressibility(config.cells_x, config.cells_y, config.cells_z, config.cell_side_x, config.cell_side_y, config.cell_side_z, shadermanager_in),
    pressure_solver(hierarchy, incompressibility),
    debug(incompressibility, shadermanager_in, config.cells_x, config.cells_y, config.cells_z, config.cell_side_x, config.cell_side_y, config.cell_side_z)
{
}

//---------------------------------------------------------------------------------------------------------------------------------
// monitors
//---------------------------------------------------------------------------------------------------------------------------------

double SteadySimulation::relative_pressure_change() const
{
    const size_t count = (size_t)config.cells_x * config.cells_y * config.cells_z;

    std::vector<float> phi(count);
    std::vector<float> p(count);

    // shader writes (pressure solve, p += phi) -> CPU read back
    glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT);

    glBindBuffer(GL_SHADER_STORAGE_BUFFER, incompressibility.pressure_correction);
    glGetBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, (GLsizeiptr)(count * sizeof(float)), phi.data());

    glBindBuffer(GL_SHADER_STORAGE_BUFFER, incompressibility.pressure);
    glGetBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, (GLsizeiptr)(count * sizeof(float)), p.data());

    // the constant mode of a pure-Neumann pressure carries no force: remove it from both before measuring
    double mean_phi = 0.0;
    double mean_p = 0.0;

    for (size_t i = 0; i < count; i++)
    {
        mean_phi += phi[i];
        mean_p += p[i];
    }

    mean_phi /= (double)count;
    mean_p /= (double)count;

    double sum_phi_squared = 0.0;
    double sum_p_squared = 0.0;

    for (size_t i = 0; i < count; i++)
    {
        sum_phi_squared += (phi[i] - mean_phi) * (phi[i] - mean_phi);
        sum_p_squared += (p[i] - mean_p) * (p[i] - mean_p);
    }

    if (sum_phi_squared == 0.0)
        return 0.0;                         // no correction at all (also covers p = 0)

    return std::sqrt(sum_phi_squared / std::max(sum_p_squared, 1e-300));
}

//---------------------------------------------------------------------------------------------------------------------------------
// pseudo-time marching
//---------------------------------------------------------------------------------------------------------------------------------

bool SteadySimulation::run_to_steady_state(GLuint source_u, GLuint source_v, GLuint source_w, add_ons *addons)
{
    const float pseudo_dt = config.pseudo_dt;
    const float projection_dt = pressure_projection_dt(config.temporal_scheme, pseudo_dt);      // dtau (BE) or 2 dtau / 3 (BDF2)

    const linear_solver_tolerances &momentum_tolerances = config.momentum_solver_tolerances;

    const GLuint u = momentum.u_system.field.data;
    const GLuint v = momentum.v_system.field.data;
    const GLuint w = momentum.w_system.field.data;

    std::cout << "[steady] pseudo-time scheme = " << (config.temporal_scheme == TemporalScheme::BDF2 ? "BDF2" : "backward Euler")
              << ", dtau = " << pseudo_dt << ", projection dt = " << projection_dt
              << ", grid = " << config.cells_x << " x " << config.cells_y << " x " << config.cells_z << std::endl;

    //---------------------------------------- this run's simulation parameters -> the UBO every kernel reads. config.temporal_scheme is the
    //                                          PSEUDO-time scheme here (make_pseudo_time_configuration); walls are pure laminar no-slip
    shadermanager.parameters = make_simulation_parameters(config);
    shadermanager.parameters.solver.dt = pseudo_dt;
    shadermanager.parameters.solver.projection_dt = projection_dt;
    shadermanager.parameters.turbulence.laminar_walls = 1;
    shadermanager.upload_parameters();

    //---------------------------------------- add-ons: one "time step" = one pseudo step
    add_on_context add_on_state;
    add_on_state.simulation = "steady_" + std::to_string(config.cells_x);
    add_on_state.density = config.density;
    add_on_state.u = u;
    add_on_state.v = v;
    add_on_state.w = w;
    add_on_state.debug = &debug;

    auto finish = [&](bool converged) { if (addons) addons->run_end(add_on_state); return converged; };

    //---------------------------------------- initial condition: projection potential only (NOT accumulated into p), then the
    //                                          pseudo-time history of the first step = the projected initial velocity
    incompressibility.incremental_pressure_correction(pressure_solver, config.pressure_solver_tolerances, u, v, w, false);

    momentum.u_system.seed_time_history();
    momentum.v_system.seed_time_history();
    momentum.w_system.seed_time_history();

    if (addons)
        addons->run_start(add_on_state);

    for (int step = 1; step <= config.max_pseudo_steps; step++)
    {
        //---------------------------------------- pseudo-time history (this object's LinearSystems only)
        momentum.u_system.save_previous_time_step_field();
        momentum.v_system.save_previous_time_step_field();
        momentum.w_system.save_previous_time_step_field();

        //---------------------------------------- lagged velocities of this step = u^k
        momentum.store_nonlinear_iterate();

        //---------------------------------------- momentum predictor (RHS carries -grad(p^k) V and the source S)
        momentum.construct_momentum_equation(incompressibility.pressure, momentum.u_system, source_u);
        u_solver.multigrid_solve_system(momentum_tolerances.absolute, momentum_tolerances.relative, momentum_tolerances.stagnation_tolerance);

        momentum.construct_momentum_equation(incompressibility.pressure, momentum.v_system, source_v);
        v_solver.multigrid_solve_system(momentum_tolerances.absolute, momentum_tolerances.relative, momentum_tolerances.stagnation_tolerance);

        momentum.construct_momentum_equation(incompressibility.pressure, momentum.w_system, source_w);
        w_solver.multigrid_solve_system(momentum_tolerances.absolute, momentum_tolerances.relative, momentum_tolerances.stagnation_tolerance);

        //---------------------------------------- incremental pressure correction: div -> phi -> projection -> p += phi
        incompressibility.incremental_pressure_correction(pressure_solver, config.pressure_solver_tolerances, u, v, w, true);

        add_on_state.time += pseudo_dt;
        add_on_state.time_step = step;

        if (addons)
        {
            addons->nonlinear_iteration_end(add_on_state);
            addons->time_step_end(add_on_state);
        }

        //---------------------------------------- steady-state monitors
        if (step % config.steady_check_interval != 0 && step != config.max_pseudo_steps)
            continue;

        const double velocity_change = momentum.calculate_nonlinear_convergence();     // u^(k+1) against u^k stored at the start of this step
        const double pressure_change = relative_pressure_change();
        const float max_divergence = debug.get_max_absolute_divergence(u, v, w);

        std::cout << "[steady] step " << step
                  << std::scientific << std::setprecision(4)
                  << "  du = " << velocity_change
                  << "  dp = " << pressure_change
                  << "  max|div| = " << max_divergence
                  << std::defaultfloat << std::setprecision(6) << std::endl;

        if (!std::isfinite(velocity_change) || !std::isfinite(pressure_change) || !std::isfinite(max_divergence))
        {
            std::cout << "[steady] a monitor is not finite: stopping (diverged)" << std::endl;
            return finish(false);
        }

        if (velocity_change < config.steady_velocity_change_tolerance && pressure_change < config.steady_pressure_change_tolerance)
        {
            std::cout << "[steady] steady state reached after " << step << " pseudo steps" << std::endl;
            return finish(true);
        }
    }

    std::cout << "[steady] NOT converged after " << config.max_pseudo_steps << " pseudo steps" << std::endl;
    return finish(false);
}
