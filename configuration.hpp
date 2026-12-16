#pragma once

#include <limits>

//------------------------------------------Numerical methods enums-------------------------------------
enum class TemporalScheme
{
    BACKWARD_EULER,
    BDF2
};

enum class ConvectionScheme
{
    UPWIND,         // first order scheme
    SECOND_ORDER_DEFERRED                   // easier architecture for 2nd order
};

enum class FluxLimiter
{
    NONE,
    MINMOD,
    VAN_LEER,
    SUPERBEE
};

enum class eddy_viscosity_model
{
    K_EPSILON,
    K_OMEGA,
    K_OMEGA_SST
};

// The GPU reads these enums as plain ints (simulation_parameters.hpp / Kernels/common/simulation_parameters.glsl): the integer
// values are part of that interface, so never reorder or insert in the middle.


//------------------------------------------Pressure correction time scale-------------------------------------
// The momentum predictor's time term puts  a0 * rho * V / dt  on the diagonal (Kernels/assemble_time.comp):
//
//     BACKWARD_EULER : a0 = 1          BDF2 : a0 = 3/2
//
// a0 = 3/2 holds on EVERY BDF2 step, including the first one (seed_time_history() sets phi_old = phi_older, the kernel still
// writes 3 rho V / (2 dt) on the diagonal).
//
// The momentum predictor carries -grad(p^k) V on its RHS. Subtracting it from the corrected equation, and neglecting the
// advection / viscous / wall operators acting on the correction (the standard projection approximation):
//
//     a0 rho V / dt (u^(k+1) - u*) = -V grad(phi),        phi = p^(k+1) - p^k
//  -> u^(k+1) = u* - (dt / a0) / rho grad(phi)
//
// and div(u^(k+1)) = 0 gives the Poisson equation for the correction
//
//     lap(phi) = rho / (dt / a0) div(u*)
//
// so the pressure solve AND the velocity projection must both use  dt_p = dt / a0  (the solve's RHS and the projection kernels
// scale with the same dt, so using one value for both keeps the corrected velocity discretely divergence free for any dt_p).
inline float pressure_projection_dt(TemporalScheme scheme, float dt)
{
    return (scheme == TemporalScheme::BDF2) ? (2.0f * dt / 3.0f) : dt;
}


//------------------------------------------Linear solver stopping criteria-------------------------------------
// The three arguments of Generic_multigrid::multigrid_solve_system and specialized_pressure_Multigrid::solve_pressure_system.
// The residuals are RMS values in the units of each system (volume integrated for the RANS systems, per unit volume for the
// pressure correction), so the absolute tolerance is scale dependent.
struct linear_solver_tolerances
{
    float absolute;                 // stop when the RMS residual <= absolute
    float relative;                 // stop when RMS residual / initial RMS residual < relative
    int stagnation_tolerance;       // consecutive stagnant convergence measurements before the solve gives up
};


// Wall function and inflow level of a RANS run (RANS::run copies them into turbulence.* of the simulation parameter block)
struct turbulence_settings
{
    float spalding_wall_smoothness;
    float reference_velocity;
    float turbulence_intensity;
    float turbulence_length_scale;
};


struct configuration
{
    // grid / domain
    int cells_x;
    int cells_y;
    int cells_z;
    float cell_side_x;
    float cell_side_y;
    float cell_side_z;
    float WIDTH;
    float HEIGHT;
    float DEPTH;

    int frame_buffer_w;
    int frame_buffer_h;

    // fluid
    float density;
    float dynamic_viscosity;

    // pressure multigrid
    int pressure_coarsest_grid;             // coarsest resolution of the pressure V-cycle (cells per axis)

    // time stepping
    float dt_max;                           // upper bound on the time step when the fluid is slow / at rest
    float simulation_needed_time;           // the run ends once this much simulated time has passed
    float frames_per_sec_offline_sim;

    TemporalScheme temporal_scheme;         // Time advancement schemes
    ConvectionScheme advection_scheme;      //Spatial discreatization scheme
    FluxLimiter flux_limiter;               // Gradients limiter inside the advection schemes

    // linear solver stopping criteria (previously hard coded at every call site; the defaults are the values the SST run used)
    linear_solver_tolerances momentum_solver_tolerances     = {1e-3f, 1e-4f, 3};    // u, v, w
    linear_solver_tolerances turbulence_solver_tolerances   = {1e-3f, 1e-4f, 3};    // k, epsilon / omega
    linear_solver_tolerances pressure_solver_tolerances     = {1e-6f, 1e-7f, 3};    // pressure correction phi (also the initial projection)

    // steady solver (SteadySimulation, pseudo-transient continuation). NaN / 0 = not set: SteadySimulation refuses to start.
    // pseudo_time_scheme is separate from temporal_scheme: physical and pseudo time never share a scheme or a history.
    float pseudo_dt                             = std::numeric_limits<float>::quiet_NaN();
    TemporalScheme pseudo_time_scheme           = TemporalScheme::BACKWARD_EULER;       // BDF2 also available
    int max_pseudo_steps                        = 0;
    int steady_check_interval                   = 0;                                    // steady-state monitors every N pseudo steps
    float steady_velocity_change_tolerance      = std::numeric_limits<float>::quiet_NaN();  // ||u^(k+1) - u^k|| / ||u^(k+1)|| per pseudo step
    float steady_pressure_change_tolerance      = std::numeric_limits<float>::quiet_NaN();  // ||phi - mean|| / ||p - mean||      per pseudo step
};