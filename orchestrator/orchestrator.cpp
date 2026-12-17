#include "orchestrator.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <fstream>
#include <iomanip>
#include <stdexcept>

#include "../Incompressible_flow/incompressible_flow.hpp"
#include "../Turbulence_models/RANS.hpp"
#include "../Renderer/visualization.hpp"
#include "../Steady_simulation/steady_simulation.hpp"
#include "../Debuggers/MMS_evaluator.hpp"

Orchestrator::Orchestrator(const configuration &config_in, ShaderManager &shadermanager)
    : config(config_in),
      shadermanager(shadermanager)
{
}

void Orchestrator::run_explicit_simulation(ShaderManager &shadermanager, const explicit_solver_hooks &hooks)
{
    // short local names for the config, identical to the names the loop used inside main.cpp
    const int cells_x = config.cells_x;
    const int cells_y = config.cells_y;
    const int cells_z = config.cells_z;
    const float cell_side_x = config.cell_side_x;
    const float cell_side_y = config.cell_side_y;
    const float cell_side_z = config.cell_side_z;
    const float density = config.density;
    float dynamic_viscosity = config.dynamic_viscosity;
    const float dt_max = config.dt_max;

    //---------------------CFL constants
    const float max_step_per_frame_x = 1.0f * cell_side_x;
    const float max_step_per_frame_y = 1.0f * cell_side_y;
    const float max_step_per_frame_z = 1.0f * cell_side_z;

    //---------------------------------------------------------------- solver resources
    explicit_simulation world(config.cells_x, config.cells_y, config.cells_z, config.cell_side_x, config.cell_side_y, config.cell_side_z, config.WIDTH, config.HEIGHT, config.frame_buffer_w, config.frame_buffer_h, shadermanager);
    world.initialize();

    incompressible_flow incompressibility(cells_x, cells_y, cells_z, cell_side_x, cell_side_y, cell_side_z, shadermanager);
    // single source of truth for the pressure multigrid levels (declared before the solver, so it outlives it)
    MultigridHierarchy hierarchy(cells_x, cells_y, cells_z, config.WIDTH, config.HEIGHT, config.DEPTH, config.pressure_coarsest_grid);
    incompressible_flow::specialized_pressure_Multigrid pressure_solver_system(hierarchy, incompressibility);

    debuggers debug(incompressibility, shadermanager, cells_x, cells_y, cells_z, cell_side_x, cell_side_y, cell_side_z);

    float diffusive_limit_denominator = (dynamic_viscosity / density) * ((2.0 / (cell_side_x * cell_side_x)) + (2.0 / (cell_side_y * cell_side_y)) + (2.0 / (cell_side_z * cell_side_z)));


    float diffusive_limit = 0.5 * (1.0 / diffusive_limit_denominator);

    //---------------------------------------------------------------- simulation parameters of this run -> the UBO every kernel reads
    // (solver.dt and solver.projection_dt follow the stage dt: re-uploaded every frame below)
    shadermanager.parameters = make_simulation_parameters(config);
    shadermanager.upload_parameters();

    //---------------------------------------------------------------- add-ons
    add_on_context add_on_state;
    add_on_state.simulation = "explicit";
    add_on_state.density = density;
    add_on_state.u = world.vx_grid_SSBO;
    add_on_state.v = world.vy_grid_SSBO;
    add_on_state.w = world.vz_grid_SSBO;
    add_on_state.debug = &debug;

    addons.run_start(add_on_state);

    double total_time = 0.0;
    auto real_start = std::chrono::high_resolution_clock::now();

    //------------------------------------------------------------MAIN LOOP--------------------------------------------------------
    while (true)
    {
        if (hooks.begin_frame && !hooks.begin_frame())
            break;

        // 2. CFL condition: dt from the fastest face velocity (post-injection, so the impulse is accounted for)
        float max_vx = world.velocity_component_reduction(world.vx_grid_SSBO, (cells_x + 1) * cells_y * cells_z);
        float max_vy = world.velocity_component_reduction(world.vy_grid_SSBO, (cells_y + 1) * cells_x * cells_z);
        float max_vz = world.velocity_component_reduction(world.vz_grid_SSBO, (cells_z + 1) * cells_y * cells_x);

        float stable_dt_vx = dt_max;
        float stable_dt_vy = dt_max;
        float stable_dt_vz = dt_max;

        if (max_vx > 1e-6f)
        {
            stable_dt_vx = std::min(stable_dt_vx, max_step_per_frame_x / max_vx);
        }

        if (max_vy > 1e-6f)
        {
            stable_dt_vy = std::min(stable_dt_vy, max_step_per_frame_y / max_vy);
        }

        if (max_vz > 1e-6f)
        {
            stable_dt_vz = std::min(stable_dt_vz, max_step_per_frame_z / max_vz);
        }

        float stable_dt_temp = std::min(stable_dt_vy, stable_dt_vx);
        float stable_dt_advective = std::min(stable_dt_temp, stable_dt_vz);
        float stable_dt = std::min(stable_dt_advective, diffusive_limit);

        // the stage dt of this frame: viscosity, advection, the pressure correction and the projection read it from the UBO
        shadermanager.parameters.solver.dt = stable_dt;
        shadermanager.parameters.solver.projection_dt = stable_dt;
        shadermanager.upload_parameters();

        addons.time_step_start(add_on_state);

        int iterations = std::ceil(dt_max / stable_dt);

        // std::cout << "iterations = " << iterations << std::endl;         //stable dt debugger

        for (int i=0; i < iterations; i++)
        {
        //COPY INTO ORIGNAL SSBO (temporary storage for first step)
        glBindBuffer(GL_COPY_READ_BUFFER, world.vx_grid_SSBO);
        glBindBuffer(GL_COPY_WRITE_BUFFER, world.vx_grid_original_SSBO);

        glCopyBufferSubData(
            GL_COPY_READ_BUFFER,
            GL_COPY_WRITE_BUFFER,
            0,
            0,
            (cells_x + 1) * cells_y * cells_z * sizeof(float)
        );

        glBindBuffer(GL_COPY_READ_BUFFER, world.vy_grid_SSBO);
        glBindBuffer(GL_COPY_WRITE_BUFFER, world.vy_grid_original_SSBO);

        glCopyBufferSubData(
            GL_COPY_READ_BUFFER,
            GL_COPY_WRITE_BUFFER,
            0,
            0,
            cells_x * (cells_y + 1) * cells_z * sizeof(float)
        );

        glBindBuffer(GL_COPY_READ_BUFFER, world.vz_grid_SSBO);
        glBindBuffer(GL_COPY_WRITE_BUFFER, world.vz_grid_original_SSBO);

        glCopyBufferSubData(
            GL_COPY_READ_BUFFER,
            GL_COPY_WRITE_BUFFER,
            0,
            0,
            cells_x * cells_y * (cells_z + 1) * sizeof(float)
        );


        glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);



        if (hooks.substep_begin)
            hooks.substep_begin();



        //------------------------------------------------------------STAGE 1 SSPRK2-----------------------------------------------
        world.viscosity_cal();

        world.WENOZ_advect();        

        // incremental pressure correction: the explicit predictor carries the current pressure (u* -= dt/rho grad p),
        // then div(u*) -> phi -> projection with phi -> p += phi
        incompressibility.subtract_pressure_gradient(world.vx_grid_SSBO, world.vy_grid_SSBO, world.vz_grid_SSBO);

        incompressibility.incremental_pressure_correction(pressure_solver_system, config.pressure_solver_tolerances, world.vx_grid_SSBO, world.vy_grid_SSBO, world.vz_grid_SSBO, true);


        if (hooks.stage1_done)
            hooks.stage1_done(world, stable_dt);

        //------------------------------------------------------STAGE 2 SSPRK2-----------------------------------------------------
        world.viscosity_cal();

        world.WENOZ_advect();

        // incremental pressure correction: the explicit predictor carries the current pressure (u* -= dt/rho grad p),
        // then div(u*) -> phi -> projection with phi -> p += phi
        incompressibility.subtract_pressure_gradient(world.vx_grid_SSBO, world.vy_grid_SSBO, world.vz_grid_SSBO);

        incompressibility.incremental_pressure_correction(pressure_solver_system, config.pressure_solver_tolerances, world.vx_grid_SSBO, world.vy_grid_SSBO, world.vz_grid_SSBO, true);

        //---------------------------------------------------FINAL BLENDED STEP------------------------------------------------------

        world.SSPRK2_blend_step();

        if (hooks.substep_end)
            hooks.substep_end(world, stable_dt);

        addons.nonlinear_iteration_end(add_on_state);

        }

        // debug.get_mean_absolute_divergence();

        //------------------------------------------- Total simulated time
        total_time += iterations * stable_dt;

        if (hooks.frame_end)
            hooks.frame_end(world, debug, total_time);

        add_on_state.time = total_time;
        add_on_state.time_step++;
        addons.time_step_end(add_on_state);

        if(total_time >= config.simulation_needed_time)
            break;
    }

    addons.run_end(add_on_state);
}

//--------------------------------------------TEMPORARY SETUP-------------------------------------------------
void flat_groups_to_3d(int totalGroups, int &gx, int &gy, int &gz)
{
    const int maxPerAxis = 65535;

    gx = std::min(totalGroups, maxPerAxis);
    int remaining = (totalGroups + gx - 1) / gx;

    gy = std::min(remaining, maxPerAxis);
    gz = (remaining + gy - 1) / gy;
}

float velocity_component_reduction(GLuint velocity, int total_elements, ShaderManager &shadermanager, std::vector <GLuint> reduction_for_CFL_SSBOs_arr)
{
    glUseProgram(shadermanager.reductional_algorithmn_comp);       //reduction program

    GLuint input = velocity;
    int n = total_elements;
    int level = 0;

    while (n > 1)
    {
        int groups = (n + 255) / 256;

        int gx, gy, gz;
        flat_groups_to_3d(groups, gx, gy, gz);

        glUniform1ui(shadermanager.reductional_algorithmn_elements_count_loc, (GLuint)n);
        glUniform1ui(shadermanager.reductional_algorithmn_total_groups_loc, (GLuint)groups);
        glUniform1i(shadermanager.reductional_algorithmn_min_or_max_loc, 2);   // 2 == max of |value| (the CFL limit needs max |velocity|); 0 == min, 1 == max

        glBindBufferBase(
            GL_SHADER_STORAGE_BUFFER,
            0,
            input);

        glBindBufferBase(
            GL_SHADER_STORAGE_BUFFER,
            1,
            reduction_for_CFL_SSBOs_arr[level]);

        glDispatchCompute(gx, gy, gz);

        glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);

        input = reduction_for_CFL_SSBOs_arr[level];
        n = groups;
        level++;
    }

    // shader writes -> CPU read back
    glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT);

    float max_value = 0.0f;

    glBindBuffer(
        GL_SHADER_STORAGE_BUFFER,
        input);

    glGetBufferSubData(
        GL_SHADER_STORAGE_BUFFER,
        0,
        sizeof(float),
        &max_value);

    return max_value;
}


void Orchestrator::run_rans(eddy_viscosity_model model, const turbulence_settings &turbulence, int fb_w, int fb_h, std::vector <GLuint> reduction_for_CFL_SSBOs_arr, FILE* ffmpeg, renderer_functions &renderer, light &Light, bool render_smoke)
{
    const int cells_x = config.cells_x;
    const int cells_y = config.cells_y;
    const int cells_z = config.cells_z;
    const float cell_side_x = config.cell_side_x;
    const float cell_side_y = config.cell_side_y;
    const float cell_side_z = config.cell_side_z;
    const float dt_max = config.dt_max;
    const float frames_per_sec_offline_sim = config.frames_per_sec_offline_sim;

    //---------------------CFL constants (smoke sub-steps only: the solver itself is implicit)
    const float max_step_per_frame_x = 1.0f * cell_side_x;
    const float max_step_per_frame_y = 1.0f * cell_side_y;
    const float max_step_per_frame_z = 1.0f * cell_side_z;
    float diffusive_limit_denominator = (config.dynamic_viscosity / config.density) * ((2.0 / (cell_side_x * cell_side_x)) + (2.0 / (cell_side_y * cell_side_y)) + (2.0 / (cell_side_z * cell_side_z)));
    float diffusive_limit = 0.5 * (1.0 / diffusive_limit_denominator);

    //---------------------renderer constants
    float raymarch_ds = 0.75 * std::min(std::min(cell_side_x, cell_side_y), cell_side_z);
    float next_save_time = 0.0;
    std::vector <uint8_t> pixels(fb_w * fb_h * 3);

    //---------------------presentation: smoke and video after every time step. The solver never depends on it
    RANS::time_step_hook advect_and_render_smoke = [&](const staggered_vector_field &velocity, debuggers &debug, double total_time)
    {
        // 2. CFL condition: dt from the fastest face velocity (post-injection, so the impulse is accounted for)
        float max_vx = velocity_component_reduction(velocity.u, (cells_x + 1) * cells_y * cells_z, shadermanager, reduction_for_CFL_SSBOs_arr);
        float max_vy = velocity_component_reduction(velocity.v, (cells_y + 1) * cells_x * cells_z, shadermanager, reduction_for_CFL_SSBOs_arr);
        float max_vz = velocity_component_reduction(velocity.w, (cells_z + 1) * cells_y * cells_x, shadermanager, reduction_for_CFL_SSBOs_arr);

        float stable_dt_vx = dt_max;
        float stable_dt_vy = dt_max;
        float stable_dt_vz = dt_max;

        if (max_vx > 1e-6f)
        {
            stable_dt_vx = std::min(stable_dt_vx, max_step_per_frame_x / max_vx);
        }

        if (max_vy > 1e-6f)
        {
            stable_dt_vy = std::min(stable_dt_vy, max_step_per_frame_y / max_vy);
        }

        if (max_vz > 1e-6f)
        {
            stable_dt_vz = std::min(stable_dt_vz, max_step_per_frame_z / max_vz);
        }

        float stable_dt_temp = std::min(stable_dt_vy, stable_dt_vx);
        float stable_dt_advective = std::min(stable_dt_temp, stable_dt_vz);
        float stable_dt = std::min(stable_dt_advective, diffusive_limit);

        int iterations = std::ceil(dt_max / stable_dt);

        // smoke-advection validation print (advection itself is unchanged): the smoke kernel is explicit, so the
        // CFL number of each sub-step (max|v| * dt / cell) must stay <= 1; sub-steps cover iterations*stable_dt >= dt_max
        {
            float cfl_per_substep = std::max(std::max(max_vx / cell_side_x, max_vy / cell_side_y), max_vz / cell_side_z) * stable_dt;
            std::cout << "[smoke] RANS dt_max = " << dt_max << ", smoke sub-steps = " << iterations << " x " << stable_dt
                      << ", CFL per sub-step = " << cfl_per_substep << (cfl_per_substep > 1.0f ? "  <-- EXCEEDS 1" : "") << std::endl;
        }

        for(int i=0; i < iterations; i++)
        {
            glBindBuffer(GL_COPY_READ_BUFFER, renderer.smokeMatter_SSBO);
            glBindBuffer(GL_COPY_WRITE_BUFFER, renderer.smokeMatter_original_SSBO);

            glCopyBufferSubData(
                GL_COPY_READ_BUFFER,
                GL_COPY_WRITE_BUFFER,
                0,
                0,
                cells_x * cells_y * cells_z * sizeof(float)
            );

            glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);

            renderer.smoke_advection_dispatch(shadermanager, velocity.u, velocity.v, velocity.w, stable_dt);
            glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);

            renderer.smoke_advection_dispatch(shadermanager, velocity.u, velocity.v, velocity.w, stable_dt);
            glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);

            renderer.final_smoke_blend(shadermanager);
            glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);
        }

        if(total_time >= next_save_time)
        {
        //-------------------------------------------------------SMOKE MATTER BASED RENDERING------------------------------------
            renderer.dual_mode_render(renderer.smokeMatter_SSBO, 0, shadermanager, debug, 0, fb_w, fb_h, raymarch_ds, Light);
            //hard coded to mode one for now
            glFinish();

            glReadPixels(
                0,
                0,
                fb_w,
                fb_h,
                GL_RGB,
                GL_UNSIGNED_BYTE,
                pixels.data());

            fwrite(
                pixels.data(),
                1,
                pixels.size(),
                ffmpeg);

            next_save_time += (1.0 / frames_per_sec_offline_sim);
        }
    };

    RANS rans(config, shadermanager, model);
    rans.run(turbulence, addons, render_smoke ? advect_and_render_smoke : RANS::time_step_hook());
}

//=================================================================================================================================
// STEADY MMS (laminar verification, one grid)
//=================================================================================================================================
MMS_error_report Orchestrator::run_steady_mms(double streamfunction_amplitude, double pressure_amplitude, bool start_from_exact_solution)
{
    // exact solution + forcing (Debuggers/) on this orchestrator's grid / domain / fluid; validates its inputs before any GPU work
    MMS_evaluator evaluator(config, streamfunction_amplitude, pressure_amplitude);

    // validates the pseudo-time settings of config before allocating anything
    SteadySimulation steady(config, shadermanager);

    if (start_from_exact_solution)
        evaluator.write_exact_solution(steady.u_field(), steady.v_field(), steady.w_field(), steady.pressure_field());

    const bool converged = steady.run_to_steady_state(evaluator.source_u(), evaluator.source_v(), evaluator.source_w(), &addons);

    if (!converged)
        std::cout << "[MMS] WARNING: the steady-state criterion was not met; the errors below include the unconverged part" << std::endl;

    MMS_error_report report = evaluator.compute_errors(steady.u_field(), steady.v_field(), steady.w_field(), steady.pressure_field());

    evaluator.print_report(report);

    return report;
}

void Orchestrator::run_implicit_momentum_solver(configuration &config)
{

    MultigridHierarchy hierarchy(config.cells_x, config.cells_y, config.cells_z, config.WIDTH, config.HEIGHT, config.DEPTH, config.pressure_coarsest_grid);
    TransportAssembler transport(hierarchy, shadermanager, config);
    ImplicitMomentumSolver momentum_solver(transport);


    incompressible_flow incompressibility(config.cells_x, config.cells_y, config.cells_z, config.cell_side_x, config.cell_side_y, config.cell_side_z, shadermanager);
    incompressible_flow::specialized_pressure_Multigrid pressure_solver(hierarchy, incompressibility);

    const float dt_max = config.dt_max;
    const int max_nonlinear_iterations = 10000;
    shadermanager.parameters = make_simulation_parameters(config);
    shadermanager.parameters.solver.dt = dt_max;
    shadermanager.parameters.solver.projection_dt = dt_max;     // for the initial projection
    shadermanager.parameters.turbulence.laminar_walls = 1;
    shadermanager.upload_parameters();


    const staggered_vector_field velocity = momentum_solver.velocity();

    // projection potential only: NOT accumulated into p (p stays 0 until the first time step's correction)
    incompressibility.incremental_pressure_correction(pressure_solver, config.pressure_solver_tolerances, velocity.u, velocity.v, velocity.w, false);

    momentum_solver.seed_time_history();

    // dt of the pressure correction AND the projection for this run's momentum time scheme: dt_max (BE), 2 dt_max / 3 (BDF2)
    shadermanager.parameters.solver.projection_dt = pressure_projection_dt(config.temporal_scheme, dt_max);
    shadermanager.upload_parameters();

    double total_time = 0.0;
    const auto real_start = std::chrono::high_resolution_clock::now();

    while(true)
    {
        momentum_solver.save_previous_time_step();
        for(int iters = 0; ; iters++)
        {
            momentum_solver.store_nonlinear_iterate();

            //---------------------------------------- momentum predictor
            momentum_solve_report momentum_report;
            momentum_solver.solve_momentum_predictor(incompressibility.pressure, {}, &momentum_report);

            incompressibility.incremental_pressure_correction(pressure_solver, config.pressure_solver_tolerances, velocity.u, velocity.v, velocity.w, true);

            std::cout << "COMPLETED U, V, W LINEAR ITERATIONS WITH STATUS " << momentum_report.status[0] << ", " << momentum_report.status[1] << ", " << momentum_report.status[2] << std::endl;

            float max_nonlinear_change = momentum_solver.calculate_nonlinear_convergence();

            if (max_nonlinear_change < 1e-4)
                break;


            if (iters == max_nonlinear_iterations)
            {
                std::cout << "The non linear convergence has stalled, or is far too slow (performed " << max_nonlinear_iterations << " iters)" << std::endl;
                break;
            }

            std::cout << "----------------------------------------------non linear iteration number = " << iters + 1 << std::endl;
        }

        const double real_time = std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - real_start).count();
        total_time += dt_max;

        
        std::cout << total_time << " and real time is " << real_time << std::endl;
        std::cout << "-------------------------------------------TIME STEP COMPLETE----------------------------------------------" << std::endl;

        if (total_time >= config.simulation_needed_time)
            break;

    }
}
