#include "implicit_momentum_solver.hpp"

#include <algorithm>
#include <cmath>

GLuint ImplicitMomentumSolver::create_SSBO(const std::vector<float> &data)
{
    GLuint ssbo;
    glGenBuffers(1, &ssbo);

    glBindBuffer(GL_SHADER_STORAGE_BUFFER, ssbo);

    glBufferData(
        GL_SHADER_STORAGE_BUFFER,
        data.size() * sizeof(float),
        data.data(),
        GL_DYNAMIC_COPY);

    return ssbo;
}

ImplicitMomentumSolver::ImplicitMomentumSolver(TransportAssembler &transport_in)
:   transport(transport_in),
    hierarchy(transport_in.hierarchy),
    shadermanager(transport_in.shadermanager),
    coefficients_stencil(transport_in.coefficients_stencil),
    u_system(hierarchy, shadermanager, fieldTopology::XFACE_CENTERED, transport_in.config),
    v_system(hierarchy, shadermanager, fieldTopology::YFACE_CENTERED, transport_in.config),
    w_system(hierarchy, shadermanager, fieldTopology::ZFACE_CENTERED, transport_in.config),
    u_solver(shadermanager, u_system, coefficients_stencil),
    v_solver(shadermanager, v_system, coefficients_stencil),
    w_solver(shadermanager, w_system, coefficients_stencil)
{
    const GridLevelInfo &fine = hierarchy.level(0);

    mu_eff = create_SSBO(std::vector<float>((size_t)fine.cells_x * fine.cells_y * fine.cells_z, transport.config.dynamic_viscosity));

    // element counts of every coarse level come from the same LinearSystems the solvers use
    for (int level = 1; level < hierarchy.level_count(); level++)
    {
        const std::vector <int> u_dims = u_system.GetLevelDimension(level);
        const std::vector <int> v_dims = v_system.GetLevelDimension(level);
        const std::vector <int> w_dims = w_system.GetLevelDimension(level);

        u_vel_hierarchy.push_back(create_SSBO(std::vector<float>((size_t)u_dims[0] * u_dims[1] * u_dims[2])));
        v_vel_hierarchy.push_back(create_SSBO(std::vector<float>((size_t)v_dims[0] * v_dims[1] * v_dims[2])));
        w_vel_hierarchy.push_back(create_SSBO(std::vector<float>((size_t)w_dims[0] * w_dims[1] * w_dims[2])));

        const GridLevelInfo &coarse = hierarchy.level(level);
        mu_eff_hierarchy.push_back(create_SSBO(std::vector<float>((size_t)coarse.cells_x * coarse.cells_y * coarse.cells_z)));
    }

    // previous-iterate buffers: same layouts as the unknowns
    previous_iterate_u = create_SSBO(std::vector<float>((size_t)u_system.x_elements * u_system.y_elements * u_system.z_elements, 0.0f));
    previous_iterate_v = create_SSBO(std::vector<float>((size_t)v_system.x_elements * v_system.y_elements * v_system.z_elements, 0.0f));
    previous_iterate_w = create_SSBO(std::vector<float>((size_t)w_system.x_elements * w_system.y_elements * w_system.z_elements, 0.0f));
}

//---------------------------------------------------------------------------------------------------------------------------------
// TIME HISTORY
//---------------------------------------------------------------------------------------------------------------------------------

void ImplicitMomentumSolver::seed_time_history()
{
    u_system.seed_time_history();
    v_system.seed_time_history();
    w_system.seed_time_history();
}

void ImplicitMomentumSolver::save_previous_time_step()
{
    u_system.save_previous_time_step_field();
    v_system.save_previous_time_step_field();
    w_system.save_previous_time_step_field();
}

//---------------------------------------------------------------------------------------------------------------------------------
// RESTRICTION OF THE PHYSICAL FIELDS
//---------------------------------------------------------------------------------------------------------------------------------

void ImplicitMomentumSolver::restrict_component(LinearSystem &linear_system, int fine_level, GLuint fine_field, GLuint coarse_field)
{
    // staggered DOF counts (N/2 + 1 along the normal axis, not (N + 1) / 2): the stride the assembly kernels read
    const std::vector <int> coarse_dimensions = linear_system.GetLevelDimension(fine_level + 1);

    glUseProgram(shadermanager.physical_fields_multigrid_generic_restriction_program);

    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, fine_field);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, coarse_field);

    hierarchy.bind_transfer_geometry(int(linear_system.field.topology), fine_level + 1);
    glUniform1i(shadermanager.generic_restriction_topology_loc, int(linear_system.field.topology));

    glDispatchCompute((coarse_dimensions[0] + 7) / 8, (coarse_dimensions[1] + 7) / 8, (coarse_dimensions[2] + 7) / 8);

    glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);         // next level reads what this dispatch wrote
}

void ImplicitMomentumSolver::restrict_vels(const staggered_vector_field &source)
{
    staggered_vector_field fine = source;

    for (int i = 0; i < hierarchy.coarse_level_count(); i++)
    {
        restrict_component(u_system, i, fine.u, u_vel_hierarchy[i]);
        restrict_component(v_system, i, fine.v, v_vel_hierarchy[i]);
        restrict_component(w_system, i, fine.w, w_vel_hierarchy[i]);

        fine = restricted_velocity(i);
    }
}

void ImplicitMomentumSolver::restrict_mu_eff()
{
    glUseProgram(shadermanager.physical_fields_multigrid_generic_restriction_program);
    glUniform1i(shadermanager.generic_restriction_topology_loc, int(fieldTopology::CELL_CENTERED));

    // level i -> level i + 1 ; level 0 is mu_eff itself, level L lives at mu_eff_hierarchy[L - 1]
    for(int i = 0; i < hierarchy.coarse_level_count(); i++)
    {
        const GridLevelInfo &coarse = hierarchy.level(i + 1);

        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, (i == 0) ? mu_eff : mu_eff_hierarchy[i - 1]);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, mu_eff_hierarchy[i]);

        hierarchy.bind_transfer_geometry(int(fieldTopology::CELL_CENTERED), i + 1);

        glDispatchCompute((coarse.cells_x + 7) / 8, (coarse.cells_y + 7) / 8, (coarse.cells_z + 7) / 8);

        glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);
    }
}

//---------------------------------------------------------------------------------------------------------------------------------
// FINE LEVEL CONTRIBUTIONS
//---------------------------------------------------------------------------------------------------------------------------------

void ImplicitMomentumSolver::add_viscosity_contribution_momentum(LinearSystem &linear_system_momentum)
{
    glUseProgram(shadermanager.viscosity_LHS_assemble);

    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, coefficients_stencil.coefficients.aP);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, coefficients_stencil.coefficients.aW);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 2, coefficients_stencil.coefficients.aE);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 3, coefficients_stencil.coefficients.aS);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 4, coefficients_stencil.coefficients.aN);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 5, coefficients_stencil.coefficients.aB);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 6, coefficients_stencil.coefficients.aT);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 7, mu_eff);

    hierarchy.bind_level_geometry(int(fieldTopology::CELL_CENTERED), 0);           // cell counts + topology
    glUniform1i(shadermanager.momentum_viscosity_LHS_assemble_topology, int(linear_system_momentum.field.topology));

    glDispatchCompute((linear_system_momentum.x_elements + 7) / 8, (linear_system_momentum.y_elements + 7) / 8, (linear_system_momentum.z_elements + 7) / 8);

    glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);

    glUseProgram(shadermanager.viscosity_RHS_assemble);

    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, coefficients_stencil.RHS_main);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, previous_iterate_u);       // velocities of the start of the nonlinear iteration (see store_nonlinear_iterate)
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 2, previous_iterate_v);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 3, previous_iterate_w);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 4, mu_eff);


    hierarchy.bind_level_geometry(int(fieldTopology::CELL_CENTERED), 0);           // cell counts + topology
    glUniform1i(shadermanager.momentum_viscosity_RHS_assemble_topology, int(linear_system_momentum.field.topology));

    glDispatchCompute((linear_system_momentum.x_elements + 7) / 8, (linear_system_momentum.y_elements + 7) / 8, (linear_system_momentum.z_elements + 7) / 8);
};

// MOMENTUM WALL FUNCTION (SPALDING), IMPLICIT:  aP += rho u_tau^2 A / |U_t|  on every tangential DOF whose CV touches a wall.
// The viscous LHS kernel adds nothing on wall faces, so this is the ONLY wall shear in the momentum operator.
void ImplicitMomentumSolver::add_wall_function_contribution_momentum(LinearSystem &linear_system_momentum)
{
    glUseProgram(shadermanager.momentum_wall_assemble);

    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, coefficients_stencil.coefficients.aP);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, previous_iterate_u);       // velocities of the start of the nonlinear iteration (see store_nonlinear_iterate)
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 2, previous_iterate_v);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 3, previous_iterate_w);

    hierarchy.bind_level_geometry(int(fieldTopology::CELL_CENTERED), 0);           // cell counts + topology
    glUniform1i(shadermanager.momentum_wall_assemble_topology, int(linear_system_momentum.field.topology));

    glDispatchCompute((linear_system_momentum.x_elements + 7) / 8, (linear_system_momentum.y_elements + 7) / 8, (linear_system_momentum.z_elements + 7) / 8);
}

// INCREMENTAL PRESSURE CORRECTION: the predictor carries the current pressure,  RHS -= (dp/dn) V  on every interior face DOF of this
// momentum system (wall-normal DOFs untouched: they stay pure Dirichlet rows). Same discrete gradient as the projection kernels.
void ImplicitMomentumSolver::add_pressure_gradient_contribution(LinearSystem &linear_system_momentum, GLuint pressure)
{
    if (pressure == 0)
        return;

    glUseProgram(shadermanager.pressure_gradient_momentum_rhs);

    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, pressure);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, coefficients_stencil.RHS_main);

    glUniform1i(shadermanager.pressure_gradient_momentum_rhs_topology, int(linear_system_momentum.field.topology));

    glDispatchCompute((linear_system_momentum.x_elements + 7) / 8, (linear_system_momentum.y_elements + 7) / 8, (linear_system_momentum.z_elements + 7) / 8);
}

void ImplicitMomentumSolver::add_momentum_source(LinearSystem &linear_system_momentum, GLuint momentum_source)
{
    if (momentum_source == 0)
        return;

    const GLuint element_count = (GLuint)((size_t)linear_system_momentum.x_elements * linear_system_momentum.y_elements * linear_system_momentum.z_elements);

    // RHS_main was just written by the pressure gradient kernel: read-modify-write needs those writes visible
    glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);

    glUseProgram(shadermanager.add_scaled_field_program);

    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, coefficients_stencil.RHS_main);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, momentum_source);

    glUniform1ui(shadermanager.add_scaled_field_element_count, element_count);
    glUniform1f(shadermanager.add_scaled_field_scale, 1.0f);

    // 256 elements per work group, flattened over x and y so no dimension passes 65535
    const GLuint groups = (element_count + 255u) / 256u;
    const GLuint groups_x = std::min(groups, 65535u);
    const GLuint groups_y = (groups + groups_x - 1u) / groups_x;

    glDispatchCompute(groups_x, groups_y, 1);
}

//---------------------------------------------------------------------------------------------------------------------------------
// COARSE LEVEL CONTRIBUTIONS
//---------------------------------------------------------------------------------------------------------------------------------

void ImplicitMomentumSolver::add_viscosity_contribution_momentum(int level_index, StencilOperator &coefficients_at_coarse_level, fieldTopology topology, GLuint &mu_eff_at_coarse_level, Levels_info &level_info)
{
    glUseProgram(shadermanager.viscosity_LHS_assemble);

    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, coefficients_at_coarse_level.aP);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, coefficients_at_coarse_level.aW);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 2, coefficients_at_coarse_level.aE);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 3, coefficients_at_coarse_level.aS);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 4, coefficients_at_coarse_level.aN);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 5, coefficients_at_coarse_level.aB);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 6, coefficients_at_coarse_level.aT);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 7, mu_eff_at_coarse_level);       

    hierarchy.bind_level_geometry(int(fieldTopology::CELL_CENTERED), level_index);
    glUniform1i(shadermanager.momentum_viscosity_LHS_assemble_topology, int(topology));
    glDispatchCompute((level_info.level_x_elements + 7) / 8, (level_info.level_y_elements + 7) / 8, (level_info.level_z_elements + 7) / 8);

    glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);
}

// Same kernel, Spalding re-solved on the restricted velocities with the coarse spacing (wall distance = coarse half cell,
// wall area = coarse face). Only the coarse aP is written.
void ImplicitMomentumSolver::add_wall_function_contribution_momentum(int level_index, StencilOperator &coefficients_at_coarse_level, fieldTopology topology, const staggered_vector_field &velocity_at_coarse_level, Levels_info &level_info)
{
    glUseProgram(shadermanager.momentum_wall_assemble);

    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, coefficients_at_coarse_level.aP);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, velocity_at_coarse_level.u);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 2, velocity_at_coarse_level.v);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 3, velocity_at_coarse_level.w);

    hierarchy.bind_level_geometry(int(fieldTopology::CELL_CENTERED), level_index);
    glUniform1i(shadermanager.momentum_wall_assemble_topology, int(topology));

    glDispatchCompute((level_info.level_x_elements + 7) / 8, (level_info.level_y_elements + 7) / 8, (level_info.level_z_elements + 7) / 8);

    glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);
}

//---------------------------------------------------------------------------------------------------------------------------------
// ASSEMBLY OF ONE COMPONENT AND MOMENTUM PREDICTOR
//---------------------------------------------------------------------------------------------------------------------------------

void ImplicitMomentumSolver::construct_momentum_equation(GLuint pressure, LinearSystem &momentum_component_system, GLuint momentum_source)
{
    transport.clear_coefficients(coefficients_stencil.coefficients);

    glBindBuffer(GL_SHADER_STORAGE_BUFFER, coefficients_stencil.RHS_main);
    glClearBufferData(GL_SHADER_STORAGE_BUFFER, GL_R32F, GL_RED, GL_FLOAT, nullptr);
    glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT | GL_SHADER_STORAGE_BARRIER_BIT);

    transport.add_time_contribution(momentum_component_system);
    glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);

    transport.add_advection_contribution(momentum_component_system, previous_iterate_velocity());
    glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);

    add_viscosity_contribution_momentum(momentum_component_system);
    glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);

    // wall shear (Spalding) on the diagonal: the viscous kernel leaves wall faces empty
    add_wall_function_contribution_momentum(momentum_component_system);
    glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);

    // incremental pressure correction: the predictor carries the current pressure, -grad(p) V on the RHS
    add_pressure_gradient_contribution(momentum_component_system, pressure);
    add_momentum_source(momentum_component_system, momentum_source);
    glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);
    
    build_momentum_coefficients_hierarchy(momentum_component_system);
    glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);
}

void ImplicitMomentumSolver::build_momentum_coefficients_hierarchy(LinearSystem &momentum_component_system)
{
    restrict_vels(previous_iterate_velocity());
    restrict_mu_eff();

    const int passes = hierarchy.coarse_level_count();

    for (int level = 0; level < passes; level++)
    {
        // --------------------------------------------------------
        // operator of the given momentum component (u, v or w)
        // --------------------------------------------------------

        transport.clear_coefficients(coefficients_stencil.multigrid_levels_coeffiecients_arr[level]);

        transport.add_time_contribution(level + 1, momentum_component_system.field.topology, coefficients_stencil.multigrid_levels_coeffiecients_arr[level], momentum_component_system.levels_info[level]);

        add_viscosity_contribution_momentum(level + 1, coefficients_stencil.multigrid_levels_coeffiecients_arr[level], momentum_component_system.field.topology, mu_eff_hierarchy[level], momentum_component_system.levels_info[level]);

        transport.add_advection_contribution(level + 1, restricted_velocity(level), momentum_component_system.field.topology, coefficients_stencil.multigrid_levels_coeffiecients_arr[level], momentum_component_system.levels_info[level]);

        add_wall_function_contribution_momentum(level + 1, coefficients_stencil.multigrid_levels_coeffiecients_arr[level], momentum_component_system.field.topology, restricted_velocity(level), momentum_component_system.levels_info[level]);
    }
}

void ImplicitMomentumSolver::solve_momentum_predictor(GLuint pressure, const staggered_vector_field &momentum_source, momentum_solve_report *report)
{
    const linear_solver_tolerances &tolerances = transport.config.momentum_solver_tolerances;

    struct momentum_component { LinearSystem &system; Generic_multigrid &solver; GLuint source; };
    momentum_component components[3] =
    {
        { u_system, u_solver, momentum_source.u },
        { v_system, v_solver, momentum_source.v },
        { w_system, w_solver, momentum_source.w }
    };

    for (int i = 0; i < 3; i++)
    {
        LinearSystem &system = components[i].system;
        Generic_multigrid &solver = components[i].solver;

        construct_momentum_equation(pressure, system, components[i].source);
        const int status = solver.multigrid_solve_system(tolerances.absolute, tolerances.relative, tolerances.stagnation_tolerance);

        if (report)
        {
            // now, not later: the next component overwrites the shared stencil
            report->status[i] = status;
            report->rms_residual[i] = solver.calculate_l2_norm() / sqrt(system.x_elements * system.y_elements * system.z_elements);
        }
    }
}

//---------------------------------------------------------------------------------------------------------------------------------
// NONLINEAR CONVERGENCE
//---------------------------------------------------------------------------------------------------------------------------------

void ImplicitMomentumSolver::store_nonlinear_iterate()
{
    // the solver kernels that produced the current fields wrote them as shader storage
    glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT);

    GLuint sources[3] = { u_system.field.data, v_system.field.data, w_system.field.data };
    GLuint targets[3] = { previous_iterate_u, previous_iterate_v, previous_iterate_w };

    GLsizeiptr sizes[3] =
    {
        (GLsizeiptr)u_system.x_elements * u_system.y_elements * u_system.z_elements * (GLsizeiptr)sizeof(float),
        (GLsizeiptr)v_system.x_elements * v_system.y_elements * v_system.z_elements * (GLsizeiptr)sizeof(float),
        (GLsizeiptr)w_system.x_elements * w_system.y_elements * w_system.z_elements * (GLsizeiptr)sizeof(float)
    };

    for (int i = 0; i < 3; i++)
    {
        glBindBuffer(GL_COPY_READ_BUFFER, sources[i]);
        glBindBuffer(GL_COPY_WRITE_BUFFER, targets[i]);

        glCopyBufferSubData(GL_COPY_READ_BUFFER, GL_COPY_WRITE_BUFFER, 0, 0, sizes[i]);

        glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);
    }
}

// u, v, w:  results[i] = sum((new - old)^2),  results[5 + i] = sum(new^2),  i = 0, 1, 2
void ImplicitMomentumSolver::reduce_velocity_changes()
{
    glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);

    GLuint new_fields[3] = { u_system.field.data, v_system.field.data, w_system.field.data };
    GLuint old_fields[3] = { previous_iterate_u, previous_iterate_v, previous_iterate_w };

    // actual DOF dimensions: XFACE (Nx+1,Ny,Nz), YFACE (Nx,Ny+1,Nz), ZFACE (Nx,Ny,Nz+1)
    int dims[3][3] =
    {
        { u_system.x_elements, u_system.y_elements, u_system.z_elements },
        { v_system.x_elements, v_system.y_elements, v_system.z_elements },
        { w_system.x_elements, w_system.y_elements, w_system.z_elements }
    };

    for (int i = 0; i < 3; i++)
    {
        transport.reduce_sum_of_squares(new_fields[i], old_fields[i], dims[i][0], dims[i][1], dims[i][2], i);         // numerator    sum((new - old)^2)
        transport.reduce_sum_of_squares(new_fields[i], 0,             dims[i][0], dims[i][1], dims[i][2], 5 + i);     // denominator  sum(new^2)
    }
}

// A field that is (numerically) zero everywhere has no relative change: the floor turns 0 / 0 into 0, and a field that collapsed to
// zero from a non-zero value gives a huge delta (not converged), never a division by zero.
double ImplicitMomentumSolver::combined_velocity_change(const float (&sums)[TransportAssembler::reduction_slot_count])
{
    const double denominator_floor = 1e-35;

    double numerator_u   = std::max((double)sums[0], 0.0);
    double denominator_u = std::max((double)sums[5 + 0], denominator_floor);

    double numerator_v   = std::max((double)sums[1], 0.0);
    double denominator_v = std::max((double)sums[5 + 1], denominator_floor);

    double numerator_w   = std::max((double)sums[2], 0.0);
    double denominator_w = std::max((double)sums[5 + 2], denominator_floor);

    return std::sqrt(numerator_u + numerator_v + numerator_w) / std::sqrt(denominator_u + denominator_v + denominator_w);
}

float ImplicitMomentumSolver::calculate_nonlinear_convergence()
{
    reduce_velocity_changes();

    float sums[TransportAssembler::reduction_slot_count];       // only the velocity slots were written and are read
    transport.read_reduction_results(sums);

    return (float)combined_velocity_change(sums);
}
