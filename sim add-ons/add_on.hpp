#pragma once

#include <glad/glad.h>
#include <functional>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

class debuggers;

//=================================================================================================================================
// ADD-ONS: optional extras (diagnostics, output files, ...) that plug into the time loop of EVERY simulation.
//
//   * ONE bool per add-on (RANS_KE_track, solver_health_track, ...). Set them before a run.
//   * At the start of a run the enabled add-ons put their functions into one call list per place in the loop.
//   * Every orchestration (explicit, k-epsilon, k-omega, k-omega SST, steady) calls run_start / time_step_start /
//     nonlinear_iteration_end / time_step_end / run_end at those places; each call executes its whole list.
//   * Disabled add-ons cost nothing: their functions are never in a list.
//
// Adding an add-on: a struct below with its state and functions, a bool switch, and a few push_backs in arm().
//=================================================================================================================================

// What an add-on can see at a call point. Each simulation fills in what it has; the rest stays 0 / nullptr / NaN.
struct add_on_context
{
    std::string simulation;                     // used for output file names, e.g. "k_omega_SST"
    double time = 0.0;                          // simulated time (at time_step_end: after the step)
    int time_step = 0;                          // completed time steps
    float density = 0.0f;

    GLuint u = 0;                               // velocity buffers
    GLuint v = 0;
    GLuint w = 0;
    GLuint k = 0;                               // turbulence fields (RANS only)
    GLuint destruction_variable = 0;            // epsilon / omega

    debuggers *debug = nullptr;

    // RMS residuals of the linear solves of the last nonlinear iteration (RANS only, NaN = not available)
    float u_residual = std::numeric_limits<float>::quiet_NaN();
    float v_residual = std::numeric_limits<float>::quiet_NaN();
    float w_residual = std::numeric_limits<float>::quiet_NaN();
    float k_residual = std::numeric_limits<float>::quiet_NaN();
    float destruction_variable_residual = std::numeric_limits<float>::quiet_NaN();
};

class add_ons
{
    public:
        //------------------------------------------- one switch per add-on
        bool RANS_KE_track = false;             // mean-flow, turbulent and total kinetic energy at every time step
        bool solver_health_track = false;       // divergence, nonlinear iterations, linear residuals, non-physical k / eps / omega

        std::string output_directory = "outputs";

        //------------------------------------------- places in the loop (called by every orchestration)
        void run_start(const add_on_context &context);                 // also arms the enabled add-ons for this run
        void time_step_start(const add_on_context &context);
        void nonlinear_iteration_end(const add_on_context &context);   // after every corrected solution (one Picard iteration,
                                                                       // one explicit substep, one pseudo step)
        void time_step_end(const add_on_context &context);
        void run_end(const add_on_context &context);

    private:
        using call = std::function<void(const add_on_context &)>;

        std::vector<call> at_run_start;
        std::vector<call> at_time_step_start;
        std::vector<call> at_nonlinear_iteration_end;
        std::vector<call> at_time_step_end;
        std::vector<call> at_run_end;

        // clears every call list, then adds the functions of every enabled add-on
        void arm();

        static void execute(const std::vector<call> &calls, const add_on_context &context);

        std::string output_path(const add_on_context &context, const char *suffix) const;

        //------------------------------------------- the add-ons
        struct RANS_KE_tracker
        {
            std::ofstream energy_file;

            void initialize_file(const std::string &path, const add_on_context &context);      // header + the initial state
            void push_KE(const add_on_context &context);
        };

        struct solver_health_tracker
        {
            std::ofstream health_file;

            double divergence_sum = 0.0;
            double divergence_max = 0.0;
            long long nonlinear_iterations = 0;
            long long time_steps = 0;

            // residual sums and counts: u, v, w, k, destruction variable (NaN samples are skipped)
            double residual_sum[5] = {};
            long long residual_count[5] = {};

            long long non_physical_k = 0;
            long long non_physical_destruction_variable = 0;

            void initialize_file(const std::string &path);
            void record_iteration(const add_on_context &context);
            void record_time_step();
            void write_summary();
        };

        RANS_KE_tracker KE_tracker;
        solver_health_tracker solver_health;
};
