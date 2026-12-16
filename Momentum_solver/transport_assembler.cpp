#include "transport_assembler.hpp"

#include <algorithm>

GLuint TransportAssembler::create_SSBO(const std::vector<float> &data)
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

TransportAssembler::TransportAssembler(const MultigridHierarchy &hierarchy_in, ShaderManager &shadermanager_in, configuration &config_in)
:   hierarchy(hierarchy_in),
    shadermanager(shadermanager_in),
    config(config_in),
    coefficients_stencil(hierarchy_in)
{
    //---------------------------------------- reduction chain (8 x 8 x 8 work groups -> one float per group)
    int current_x = hierarchy.level(0).cells_x + 1;
    int current_y = hierarchy.level(0).cells_y + 1;
    int current_z = hierarchy.level(0).cells_z + 1;

    while (current_x > 1 || current_y > 1 || current_z > 1)
    {
        current_x = (current_x + 7) / 8;
        current_y = (current_y + 7) / 8;
        current_z = (current_z + 7) / 8;

        nonlinear_reduction_chain.push_back(create_SSBO(std::vector<float>((size_t)current_x * current_y * current_z, 0.0f)));
    }

    nonlinear_reduction_results = create_SSBO(std::vector<float>(reduction_slot_count, 0.0f));
}

void TransportAssembler::clear_coefficients(StencilOperator &stencil)
{
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, stencil.aP);
    glClearBufferData(GL_SHADER_STORAGE_BUFFER, GL_R32F, GL_RED, GL_FLOAT, nullptr);

    glBindBuffer(GL_SHADER_STORAGE_BUFFER, stencil.aW);
    glClearBufferData(GL_SHADER_STORAGE_BUFFER, GL_R32F, GL_RED, GL_FLOAT, nullptr);
    
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, stencil.aE);
    glClearBufferData(GL_SHADER_STORAGE_BUFFER, GL_R32F, GL_RED, GL_FLOAT, nullptr);
    
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, stencil.aS);
    glClearBufferData(GL_SHADER_STORAGE_BUFFER, GL_R32F, GL_RED, GL_FLOAT, nullptr);
    
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, stencil.aN);
    glClearBufferData(GL_SHADER_STORAGE_BUFFER, GL_R32F, GL_RED, GL_FLOAT, nullptr);
    
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, stencil.aB);
    glClearBufferData(GL_SHADER_STORAGE_BUFFER, GL_R32F, GL_RED, GL_FLOAT, nullptr);
    
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, stencil.aT);
    glClearBufferData(GL_SHADER_STORAGE_BUFFER, GL_R32F, GL_RED, GL_FLOAT, nullptr);
}

//---------------------------------------------------------------------------------------------------------------------------------
// FINE LEVEL
//---------------------------------------------------------------------------------------------------------------------------------

// IN BACKWARD EULER, this function MUST use the previous converged non linear iteration value of phi
void TransportAssembler::add_time_contribution(LinearSystem &linear_system)                                          // COMMON MATRIX CONSTRUCTION FUNCTION  (u, v, w and k, eps)
{
    glUseProgram(shadermanager.time_assemble);

    hierarchy.bind_level_geometry(int(linear_system.field.topology), 0);
    glUniform1i(shadermanager.time_assemble_topology, int(linear_system.field.topology));
    glUniform1i(shadermanager.time_assemble_coarse_assembly, GL_FALSE);

    if(config.temporal_scheme == TemporalScheme::BACKWARD_EULER)
    {
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, linear_system.previous_time_step_field);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 2, coefficients_stencil.coefficients.aP);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 3, coefficients_stencil.RHS_main);
    }
    else if(config.temporal_scheme == TemporalScheme::BDF2)
    {
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, linear_system.previous_time_step_field);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, linear_system.pre_previous_time_step_field);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 2, coefficients_stencil.coefficients.aP);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 3, coefficients_stencil.RHS_main); 
    }

    glDispatchCompute((linear_system.x_elements + 7) / 8, (linear_system.y_elements + 7) / 8, (linear_system.z_elements + 7) / 8);
}

void TransportAssembler::add_advection_contribution(LinearSystem &linear_system, const staggered_vector_field &advecting_velocity)
{
    glUseProgram(shadermanager.advection_assemble);

    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, coefficients_stencil.coefficients.aP);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, coefficients_stencil.coefficients.aW);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 2, coefficients_stencil.coefficients.aE);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 3, coefficients_stencil.coefficients.aS);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 4, coefficients_stencil.coefficients.aN);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 5, coefficients_stencil.coefficients.aB);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 6, coefficients_stencil.coefficients.aT);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 7, advecting_velocity.u);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 8, advecting_velocity.v);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 9, advecting_velocity.w);

    hierarchy.bind_level_geometry(int(fieldTopology::CELL_CENTERED), 0);           // cell counts + topology
    glUniform1i(shadermanager.advection_assemble_topology, int(linear_system.field.topology));

    // The matrix is first-order upwind for every scheme. For the second-order deferred scheme the kernel also needs the unknown at its latest iterate (phi)
    // and the RHS to subtract the corrections from (RHS_phi); these two bindings are only attached in that case.
    glUniform1i(shadermanager.advection_assemble_coarse_assembly, GL_FALSE);     // finest level: solver.convection_scheme / solver.flux_limiter

    if(config.advection_scheme == ConvectionScheme::SECOND_ORDER_DEFERRED)
    {
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 10, linear_system.field.data);               // unknown: not yet solved in this assembly, so it holds the last iterate
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 11, coefficients_stencil.RHS_main);
    }


    glDispatchCompute((linear_system.x_elements + 7) / 8, (linear_system.y_elements + 7) / 8, (linear_system.z_elements + 7) / 8);
}

//---------------------------------------------------------------------------------------------------------------------------------
// COARSE LEVELS
//---------------------------------------------------------------------------------------------------------------------------------

void TransportAssembler::add_time_contribution(int level_index, fieldTopology topology, StencilOperator &coefficients_at_coarse_level, Levels_info &level_info)
{
    glUseProgram(shadermanager.time_assemble);
    hierarchy.bind_level_geometry(int(topology), level_index);
    glUniform1i(shadermanager.time_assemble_topology, int(topology));
    glUniform1i(shadermanager.time_assemble_coarse_assembly, GL_TRUE);

    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 2, coefficients_at_coarse_level.aP);     // binding 2 = aP in assemble_time.comp (0 / 1 = phi_old / phi_older, not read on coarse levels); only the coarse diagonal is written

    glDispatchCompute((level_info.level_x_elements + 7) / 8, (level_info.level_y_elements + 7) / 8, (level_info.level_z_elements + 7) / 8);
    glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);
}

void TransportAssembler::add_advection_contribution(int level_index, const staggered_vector_field &advecting_velocity, fieldTopology topology, StencilOperator &coefficients_at_coarse_level, Levels_info &level_info)
{
    glUseProgram(shadermanager.advection_assemble);

    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, coefficients_at_coarse_level.aP);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, coefficients_at_coarse_level.aW);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 2, coefficients_at_coarse_level.aE);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 3, coefficients_at_coarse_level.aS);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 4, coefficients_at_coarse_level.aN);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 5, coefficients_at_coarse_level.aB);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 6, coefficients_at_coarse_level.aT);

    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 7, advecting_velocity.u);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 8, advecting_velocity.v);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 9, advecting_velocity.w);

    hierarchy.bind_level_geometry(int(fieldTopology::CELL_CENTERED), level_index);
    glUniform1i(shadermanager.advection_assemble_topology, int(topology));

    // Every multigrid level carries the SAME first-order upwind operator: the second-order accuracy lives only in the fine-level RHS
    // (deferred correction). The coarse systems are residual equations with a restricted RHS, so no correction (and no phi / RHS_phi) here.
    glUniform1i(shadermanager.advection_assemble_coarse_assembly, GL_TRUE);      // coarse level: always first-order upwind


    glDispatchCompute((level_info.level_x_elements + 7) / 8, (level_info.level_y_elements + 7) / 8, (level_info.level_z_elements + 7) / 8);

    glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);
}

//---------------------------------------------------------------------------------------------------------------------------------
// REDUCTIONS
//---------------------------------------------------------------------------------------------------------------------------------

void TransportAssembler::reduce_sum_of_squares(GLuint new_field, GLuint old_field, int field_x, int field_y, int field_z, int result_slot)
{
    //---------------------------------------- first pass: squares the input  ((new - old)^2  or  new^2)
    if (old_field != 0)
    {
        glUseProgram(shadermanager.difference_sq_summation);

        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, new_field);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, old_field);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 2, nonlinear_reduction_chain[0]);

        glUniform1ui(shadermanager.diff_sq_field_x, field_x);
        glUniform1ui(shadermanager.diff_sq_field_y, field_y);
        glUniform1ui(shadermanager.diff_sq_field_z, field_z);
    }
    else
    {
        glUseProgram(shadermanager.L2_norm_summation_of_sq);

        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, new_field);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, nonlinear_reduction_chain[0]);

        glUniform1ui(shadermanager.l2_field_x, field_x);
        glUniform1ui(shadermanager.l2_field_y, field_y);
        glUniform1ui(shadermanager.l2_field_z, field_z);
        glUniform1i(shadermanager.l2_squared_input, GL_FALSE);
    }

    int current_x = (field_x + 7) / 8;
    int current_y = (field_y + 7) / 8;
    int current_z = (field_z + 7) / 8;

    glDispatchCompute(current_x, current_y, current_z);

    glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);

    //---------------------------------------- later passes: plain sums of already-squared partial sums (squared_input = true)
    int level = 0;

    glUseProgram(shadermanager.L2_norm_summation_of_sq);
    glUniform1i(shadermanager.l2_squared_input, GL_TRUE);

    while (current_x > 1 || current_y > 1 || current_z > 1)
    {
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, nonlinear_reduction_chain[level]);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, nonlinear_reduction_chain[level + 1]);

        // the previous pass wrote one value per work group at its flat group index: read back as a (groups_x, groups_y, groups_z) field
        glUniform1ui(shadermanager.l2_field_x, current_x);
        glUniform1ui(shadermanager.l2_field_y, current_y);
        glUniform1ui(shadermanager.l2_field_z, current_z);

        current_x = (current_x + 7) / 8;
        current_y = (current_y + 7) / 8;
        current_z = (current_z + 7) / 8;

        glDispatchCompute(current_x, current_y, current_z);

        glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);

        level++;
    }

    //---------------------------------------- final scalar -> results[slot]  (GPU -> GPU, no CPU transfer here)
    glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT);

    glBindBuffer(GL_COPY_READ_BUFFER, nonlinear_reduction_chain[level]);
    glBindBuffer(GL_COPY_WRITE_BUFFER, nonlinear_reduction_results);

    glCopyBufferSubData(GL_COPY_READ_BUFFER, GL_COPY_WRITE_BUFFER, 0, result_slot * sizeof(float), sizeof(float));

    
}

void TransportAssembler::read_reduction_results(float (&sums)[reduction_slot_count])
{
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, nonlinear_reduction_results);
    glGetBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, sizeof(sums), sums);
}
