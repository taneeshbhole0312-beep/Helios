#include "RANS.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>

#include "../Initial_conditions/shear_layer.hpp"

//---------------------------------------------------------------------------------------------------------------------------------
// MODEL TABLE: the only place where the models differ in the loop. Rows in the order of eddy_viscosity_model
//---------------------------------------------------------------------------------------------------------------------------------

const RANS::model_description RANS::model_table[] =
{
    // name, initialize_fields, before_k_equation, after_linear_solve, update_mu_eff
    {
        "k_epsilon",
        &turbulence_equations::initialize_k_epsilon_RANS_fields,
        &turbulence_equations::no_extra_step,
        &turbulence_equations::no_extra_step,
        &turbulence_equations::update_mu_eff_k_eps
    },
    {
        "k_omega",
        &turbulence_equations::initialize_k_omega_RANS_fields,
        &turbulence_equations::no_extra_step,
        &turbulence_equations::no_extra_step,
        &turbulence_equations::update_mu_eff_k_omega
    },
    {
        "k_omega_SST",
        &turbulence_equations::initialize_k_omega_SST_RANS_fields,
        &turbulence_equations::prepare_SST_blending,
        &turbulence_equations::enforce_positivity,          // no zero / negative k or omega reaches the next assembly, F1 or mu_eff
        &turbulence_equations::update_mu_eff_k_omega_SST
    }
};

static_assert(int(eddy_viscosity_model::K_EPSILON) == 0 && int(eddy_viscosity_model::K_OMEGA) == 1 && int(eddy_viscosity_model::K_OMEGA_SST) == 2,
              "the rows of RANS::model_table follow the order of eddy_viscosity_model");

RANS::RANS(configuration &config_in, ShaderManager &shadermanager_in, eddy_viscosity_model model_in)
:   config(config_in),
    shadermanager(shadermanager_in),
    model(model_in),
    model_steps(model_table[int(model_in)]),
    hierarchy(config.cells_x, config.cells_y, config.cells_z, config.WIDTH, config.HEIGHT, config.DEPTH, 8),
    transport(hierarchy, shadermanager, config),
    momentum(transport),
    incompressibility(config.cells_x, config.cells_y, config.cells_z, config.cell_side_x, config.cell_side_y, config.cell_side_z, shadermanager),
    pressure_solver(hierarchy, incompressibility),
    k_model(transport, momentum, model),
    destruction_variable_model(k_model),
    k_solver(shadermanager, k_model.KSystem, transport.coefficients_stencil),
    destruction_variable_solver(shadermanager, destruction_variable_model.destruction_variable_system, transport.coefficients_stencil),
    debug(incompressibility, shadermanager, config.cells_x, config.cells_y, config.cells_z, config.cell_side_x, config.cell_side_y, config.cell_side_z)
{
}

//---------------------------------------------------------------------------------------------------------------------------------
// TIME LOOP
//---------------------------------------------------------------------------------------------------------------------------------

bool RANS::run(const turbulence_settings &turbulence, add_ons &addons, const time_step_hook &time_step_done)
{
    const float dt_max = config.dt_max;
    const int max_nonlinear_iterations = 10000;
    const staggered_vector_field velocity = momentum.velocity();

    upload_simulation_parameters(turbulence);

    initialize_shear_layer(hierarchy, velocity);

    if (!(destruction_variable_model.*model_steps.initialize_fields)())
    {
        std::cout << "Initialization failed for " << model_steps.name << std::endl;
        return false;
    }

    // projection potential only: NOT accumulated into p (p stays 0 until the first time step's correction)
    incompressibility.incremental_pressure_correction(pressure_solver, config.pressure_solver_tolerances, velocity.u, velocity.v, velocity.w, false);

    // dt of the pressure correction AND the projection for this run's momentum time scheme: dt_max (BE), 2 dt_max / 3 (BDF2)
    shadermanager.parameters.solver.projection_dt = pressure_projection_dt(config.temporal_scheme, dt_max);
    shadermanager.upload_parameters();

    // time history of the very first step = the initial (post initial projection) fields, so BDF2 starts from phi^(n-1) = phi^(n-2) = phi^0
    seed_time_history();

    //---------------------------------------------------------------- add-ons (energy history, solver health, ...: sim add-ons/add_on.hpp)
    add_on_context add_on_state;
    add_on_state.simulation = model_steps.name;
    add_on_state.density = config.density;
    add_on_state.u = velocity.u;
    add_on_state.v = velocity.v;
    add_on_state.w = velocity.w;
    add_on_state.k = k_model.k_field();
    add_on_state.destruction_variable = destruction_variable_model.destruction_variable_field();
    add_on_state.debug = &debug;

    addons.run_start(add_on_state);

    double total_time = 0.0;
    const auto real_start = std::chrono::high_resolution_clock::now();

    while (true)
    {
        save_previous_time_step();

        for (int iteration = 1; ; iteration++)
        {
            const float max_nonlinear_change = solve_nonlinear_iteration(add_on_state);
            addons.nonlinear_iteration_end(add_on_state);

            if (max_nonlinear_change < 1e-4)
                break;

            if (iteration == max_nonlinear_iterations)
            {
                std::cout << "The non linear convergence has stalled, or is far too slow (performed " << max_nonlinear_iterations << " iters)" << std::endl;
                break;
            }

            std::cout << "----------------------------------------------non linear iteration number = " << iteration + 1 << std::endl;
        }

        if (time_step_done)
            time_step_done(velocity, debug, total_time);

        const double real_time = std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - real_start).count();

        total_time += dt_max;

        add_on_state.time = total_time;
        add_on_state.time_step++;
        addons.time_step_end(add_on_state);

        std::cout << total_time << " and real time is " << real_time << std::endl;
        std::cout << "-------------------------------------------TIME STEP COMPLETE----------------------------------------------" << std::endl;

        if (total_time >= config.simulation_needed_time)
            break;
    }

    addons.run_end(add_on_state);

    return true;
}

float RANS::solve_nonlinear_iteration(add_on_context &add_on_state)
{
    store_nonlinear_iterate();

    //---------------------------------------- momentum predictor
    momentum_solve_report momentum_report;
    momentum.solve_momentum_predictor(incompressibility.pressure, {}, &momentum_report);

    std::cout << "COMPLETED U, V, W LINEAR ITERATIONS WITH STATUS " << momentum_report.status[0] << ", " << momentum_report.status[1] << ", " << momentum_report.status[2] << std::endl;

    //---------------------------------------- incremental pressure correction: div(u*) -> phi (dt_p) -> projection with phi -> p += phi
    const staggered_vector_field velocity = momentum.velocity();
    incompressibility.incremental_pressure_correction(pressure_solver, config.pressure_solver_tolerances, velocity.u, velocity.v, velocity.w, true);

    //---------------------------------------- k, then epsilon / omega (one shared stencil: assemble and solve one after another)
    destruction_variable_model.restrict_k_and_destruction_variable();
    (destruction_variable_model.*model_steps.before_k_equation)();

    k_model.construct_K_equation(destruction_variable_model.destruction_variable_field());
    k_model.construct_K_equation_hierarchy(destruction_variable_model.destruction_variable_hierarchy);
    add_on_state.k_residual = solve_turbulence_equation(k_solver, "K");

    destruction_variable_model.construct_destruction_variable_equation();
    destruction_variable_model.construct_destruction_variable_equation_hierarchy();
    add_on_state.destruction_variable_residual = solve_turbulence_equation(destruction_variable_solver, "EPSILON / OMEGA");

    //---------------------------------------- coupling back into momentum
    (destruction_variable_model.*model_steps.update_mu_eff)();

    add_on_state.u_residual = momentum_report.rms_residual[0];
    add_on_state.v_residual = momentum_report.rms_residual[1];
    add_on_state.w_residual = momentum_report.rms_residual[2];

    return calculate_nonlinear_convergence();
}

float RANS::solve_turbulence_equation(Generic_multigrid &solver, const char *equation_name)
{
    const linear_solver_tolerances &tolerances = config.turbulence_solver_tolerances;

    const int status = solver.multigrid_solve_system(tolerances.absolute, tolerances.relative, tolerances.stagnation_tolerance);
    std::cout << "SOLVED " << equation_name << " SYSTEM WITH STATUS " << status << std::endl;

    (destruction_variable_model.*model_steps.after_linear_solve)();

    return solver.calculate_l2_norm() / sqrt(config.cells_x * config.cells_y * config.cells_z);
}

//---------------------------------------------------------------------------------------------------------------------------------
// SETUP AND TIME HISTORY
//---------------------------------------------------------------------------------------------------------------------------------

// config = what the user asked for; shadermanager.parameters = what this run really uses (the UBO every kernel reads)
void RANS::upload_simulation_parameters(const turbulence_settings &turbulence)
{
    shadermanager.parameters = make_simulation_parameters(config);
    shadermanager.parameters.solver.dt = config.dt_max;
    shadermanager.parameters.solver.projection_dt = config.dt_max;                   // the one-off initial projection uses dt_max
    shadermanager.parameters.turbulence.eddy_viscosity_model = int(model);
    shadermanager.parameters.turbulence.spalding_wall_smoothness = turbulence.spalding_wall_smoothness;
    shadermanager.parameters.turbulence.reference_velocity = turbulence.reference_velocity;
    shadermanager.parameters.turbulence.turbulence_intensity = turbulence.turbulence_intensity;
    shadermanager.parameters.turbulence.turbulence_length_scale = turbulence.turbulence_length_scale;
    shadermanager.upload_parameters();
}

void RANS::seed_time_history()
{
    momentum.seed_time_history();
    k_model.KSystem.seed_time_history();
    destruction_variable_model.destruction_variable_system.seed_time_history();
}

void RANS::save_previous_time_step()
{
    momentum.save_previous_time_step();
    k_model.KSystem.save_previous_time_step_field();
    destruction_variable_model.destruction_variable_system.save_previous_time_step_field();
}

//---------------------------------------------------------------------------------------------------------------------------------
// NONLINEAR (PICARD) CONVERGENCE: the momentum solver handles u, v, w, the turbulence fields are added here
//---------------------------------------------------------------------------------------------------------------------------------

void RANS::store_nonlinear_iterate()
{
    momentum.store_nonlinear_iterate();          // includes the barrier for the solver writes

    const GLuint sources[2] = { k_model.k_field(), destruction_variable_model.destruction_variable_field() };
    const GLuint targets[2] = { k_model.previous_iterate_k, k_model.previous_iterate_destruction_variable };

    const GLsizeiptr size = (GLsizeiptr)config.cells_x * config.cells_y * config.cells_z * (GLsizeiptr)sizeof(float);

    for (int i = 0; i < 2; i++)
    {
        glBindBuffer(GL_COPY_READ_BUFFER, sources[i]);
        glBindBuffer(GL_COPY_WRITE_BUFFER, targets[i]);

        glCopyBufferSubData(GL_COPY_READ_BUFFER, GL_COPY_WRITE_BUFFER, 0, 0, size);

        glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);
    }
}

float RANS::calculate_nonlinear_convergence()
{
    momentum.reduce_velocity_changes();          // slots 0..2 and 5..7

    const GLuint new_fields[2] = { k_model.k_field(), destruction_variable_model.destruction_variable_field() };
    const GLuint old_fields[2] = { k_model.previous_iterate_k, k_model.previous_iterate_destruction_variable };

    for (int i = 0; i < 2; i++)
    {
        transport.reduce_sum_of_squares(new_fields[i], old_fields[i], config.cells_x, config.cells_y, config.cells_z, 3 + i);      // sum((new - old)^2)
        transport.reduce_sum_of_squares(new_fields[i], 0,             config.cells_x, config.cells_y, config.cells_z, 8 + i);      // sum(new^2)
    }

    float sums[TransportAssembler::reduction_slot_count];
    transport.read_reduction_results(sums);

    const double denominator_floor = 1e-35;      // a field that is zero everywhere: 0 / floor = 0, converged

    double max_delta = ImplicitMomentumSolver::combined_velocity_change(sums);

    for (int i = 0; i < 2; i++)
    {
        const double numerator = std::max((double)sums[3 + i], 0.0);
        const double denominator = std::max((double)sums[8 + i], denominator_floor);

        max_delta = std::max(max_delta, std::sqrt(numerator / denominator));
    }

    return (float)max_delta;
}
