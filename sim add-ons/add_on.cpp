#include "add_on.hpp"
#include "../Debuggers/debuggers.hpp"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <iomanip>
#include <stdexcept>

//---------------------------------------------------------------------------------------------------------------------------------
// call lists
//---------------------------------------------------------------------------------------------------------------------------------

void add_ons::arm()
{
    at_run_start.clear();
    at_time_step_start.clear();
    at_nonlinear_iteration_end.clear();
    at_time_step_end.clear();
    at_run_end.clear();

    if (RANS_KE_track)
    {
        at_run_start.push_back([this](const add_on_context &c) { KE_tracker.initialize_file(output_path(c, "_energy_history.csv"), c); });
        at_time_step_end.push_back([this](const add_on_context &c) { KE_tracker.push_KE(c); });
    }

    if (solver_health_track)
    {
        at_run_start.push_back([this](const add_on_context &c) { solver_health = solver_health_tracker{}; solver_health.initialize_file(output_path(c, "_solver_health.csv")); });
        at_nonlinear_iteration_end.push_back([this](const add_on_context &c) { solver_health.record_iteration(c); });
        at_time_step_end.push_back([this](const add_on_context &) { solver_health.record_time_step(); });
        at_run_end.push_back([this](const add_on_context &) { solver_health.write_summary(); });
    }
}

void add_ons::execute(const std::vector<call> &calls, const add_on_context &context)
{
    for (const call &function : calls)
        function(context);
}

void add_ons::run_start(const add_on_context &context)
{
    arm();
    execute(at_run_start, context);
}

void add_ons::time_step_start(const add_on_context &context)        { execute(at_time_step_start, context); }
void add_ons::nonlinear_iteration_end(const add_on_context &context) { execute(at_nonlinear_iteration_end, context); }
void add_ons::time_step_end(const add_on_context &context)          { execute(at_time_step_end, context); }
void add_ons::run_end(const add_on_context &context)                { execute(at_run_end, context); }

std::string add_ons::output_path(const add_on_context &context, const char *suffix) const
{
    std::filesystem::create_directories(output_directory);
    return (std::filesystem::path(output_directory) / (context.simulation + suffix)).string();
}

//---------------------------------------------------------------------------------------------------------------------------------
// RANS_KE_tracker: time, mean-flow KE, turbulent KE (0 without a k field), total KE
//---------------------------------------------------------------------------------------------------------------------------------

void add_ons::RANS_KE_tracker::initialize_file(const std::string &path, const add_on_context &context)
{
    energy_file = std::ofstream(path);

    if (!energy_file.is_open())
        throw std::runtime_error("Could not open " + path);

    energy_file << "time,mean_flow_ke,turbulent_ke,total_ke\n";
    energy_file << std::setprecision(15);

    push_KE(context);                       // the initial state
}

void add_ons::RANS_KE_tracker::push_KE(const add_on_context &context)
{
    if (context.debug == nullptr)
        return;

    const double mean_flow_KE = context.debug->get_mean_flow_kinetic_energy(context.u, context.v, context.w, context.density);
    const double turbulent_KE = (context.k != 0) ? context.debug->get_turbulent_kinetic_energy(context.k, context.density) : 0.0;

    energy_file << context.time << ',' << mean_flow_KE << ',' << turbulent_KE << ',' << turbulent_KE + mean_flow_KE << '\n';
}

//---------------------------------------------------------------------------------------------------------------------------------
// solver_health_tracker: one summary row at the end of the run
//---------------------------------------------------------------------------------------------------------------------------------

void add_ons::solver_health_tracker::initialize_file(const std::string &path)
{
    health_file = std::ofstream(path);

    if (!health_file.is_open())
        throw std::runtime_error("Could not open " + path);

    health_file << "avg_divergence,max_divergence,avg_non_linear_iters,avg_k_residual_rms,avg_destruction_variable_residual_rms,"
                   "avg_u_residual_rms,avg_v_residual_rms,avg_w_residual_rms,cells_with_non_physical_k_values,cells_with_non_physical_des_values\n";
    health_file << std::setprecision(15);
}

void add_ons::solver_health_tracker::record_iteration(const add_on_context &context)
{
    nonlinear_iterations++;

    const float residuals[5] = { context.u_residual, context.v_residual, context.w_residual, context.k_residual, context.destruction_variable_residual };

    for (int i = 0; i < 5; i++)
    {
        if (std::isnan(residuals[i]))
            continue;

        residual_sum[i] += residuals[i];
        residual_count[i]++;
    }

    if (context.debug == nullptr)
        return;

    divergence_sum += context.debug->get_mean_absolute_divergence(context.u, context.v, context.w);
    divergence_max = std::max(divergence_max, (double)context.debug->get_max_absolute_divergence(context.u, context.v, context.w));

    if (context.k != 0 && context.destruction_variable != 0)
    {
        std::vector<int> count = context.debug->check_non_physical_turbulence_quantities(context.k, context.destruction_variable);

        non_physical_k += count[0];
        non_physical_destruction_variable += count[1];
    }
}

void add_ons::solver_health_tracker::record_time_step()
{
    time_steps++;
}

void add_ons::solver_health_tracker::write_summary()
{
    const double nan = std::numeric_limits<double>::quiet_NaN();

    auto average = [nan](double sum, long long count) { return count > 0 ? sum / (double)count : nan; };

    health_file << average(divergence_sum, nonlinear_iterations) << ','
                << divergence_max << ','
                << average((double)nonlinear_iterations, time_steps) << ','
                << average(residual_sum[3], residual_count[3]) << ','
                << average(residual_sum[4], residual_count[4]) << ','
                << average(residual_sum[0], residual_count[0]) << ','
                << average(residual_sum[1], residual_count[1]) << ','
                << average(residual_sum[2], residual_count[2]) << ','
                << non_physical_k << ','
                << non_physical_destruction_variable << '\n';
}
