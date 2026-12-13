#include "shader_manager.hpp"
#include <algorithm>
#include <fstream>
#include <sstream>
#include <iostream>
#include <string>
#include <vector>

std::string ShaderManager::loadFile(const char *path)
{
    std::ifstream file(path);

    if (!file.is_open())
    {
        std::cout << "FAILED TO OPEN: " << path << std::endl;
        exit(1);
    }

    std::stringstream buffer;
    buffer << file.rdbuf();
    return buffer.str();
}

// Kernels/common/simulation_parameters.glsl goes right after the #version line (it must stay the first directive), then a #line
// directive so the compiler's line numbers still match the kernel file.
std::string ShaderManager::inject_simulation_parameters(const std::string &source, const char *label)
{
    size_t version = (source.compare(0, 8, "#version") == 0) ? 0 : source.find("\n#version");

    if (version == std::string::npos)
    {
        std::cout << "NO #version DIRECTIVE IN: " << label << std::endl;
        exit(1);
    }

    if (version != 0)
        version++;                                              // skip the '\n'

    const size_t version_line = 1 + (size_t)std::count(source.begin(), source.begin() + version, '\n');
    const size_t line_end = source.find('\n', version);

    if (line_end == std::string::npos)
        return source + "\n" + simulation_parameters_glsl + "\n";

    return source.substr(0, line_end + 1) + simulation_parameters_glsl + "\n#line " + std::to_string(version_line + 1) + "\n" + source.substr(line_end + 1);
}

GLuint ShaderManager::createComputeShader(const char *path)
{
    return createComputeProgram(inject_simulation_parameters(loadFile(path), path), path);
}

GLuint ShaderManager::createComputeProgram(const std::string &source, const char *label)
{
    const char *src = source.c_str();
    const char *path = label;

    GLuint shader = glCreateShader(GL_COMPUTE_SHADER);
    std::cout << "Compiling: " << path << "\n";
    // std::cout << source << "\n";
    glShaderSource(shader, 1, &src, nullptr);
    glCompileShader(shader);

    GLint success;
    glGetShaderiv(shader, GL_COMPILE_STATUS, &success);

    if (!success)
    {
        char infoLog[512];
        glGetShaderInfoLog(shader, 512, nullptr, infoLog);
        std::cout << "Shader Compile Error:\n"
                  << infoLog << std::endl;
    }

    GLuint program = glCreateProgram();
    glAttachShader(program, shader);
    glLinkProgram(program);

    GLint linked;
    glGetProgramiv(program, GL_LINK_STATUS, &linked);

    if (!linked)
    {
        char infoLog[1024];
        glGetProgramInfoLog(
            program,
            1024,
            nullptr,
            infoLog);

        std::cout << infoLog << std::endl;
        exit(0);
    }

    glDeleteShader(shader);

    return program;
}

GLuint ShaderManager::createShader(const char *vertexPath, const char *fragmentPath)
{
    std::string vertexSource = loadFile(vertexPath);
    std::string fragmentSource = loadFile(fragmentPath);

    const char *vsrc = vertexSource.c_str();
    const char *fsrc = fragmentSource.c_str();

    GLuint vertexShader = glCreateShader(GL_VERTEX_SHADER);

    glShaderSource(vertexShader, 1, &vsrc, nullptr);

    glCompileShader(vertexShader);

    GLuint fragmentShader = glCreateShader(GL_FRAGMENT_SHADER);

    glShaderSource(fragmentShader, 1, &fsrc, nullptr);

    glCompileShader(fragmentShader);

    GLuint program = glCreateProgram();

    glAttachShader(program, vertexShader);
    glAttachShader(program, fragmentShader);

    glLinkProgram(program);

    glDeleteShader(vertexShader);
    glDeleteShader(fragmentShader);

    return program;
}

//---------------------------------------------------------------------------------------------------------------------------------
// SIMULATION PARAMETER UBO
//---------------------------------------------------------------------------------------------------------------------------------

void ShaderManager::create_simulation_parameters_ubo()
{
    GLint max_block_size = 0;
    glGetIntegerv(GL_MAX_UNIFORM_BLOCK_SIZE, &max_block_size);

    if ((GLint64)sizeof(SimulationParameters) > (GLint64)max_block_size)
    {
        std::cerr << "SimulationParameters is " << sizeof(SimulationParameters) << " bytes, but this GPU allows uniform blocks of at most "
                  << max_block_size << " bytes (GL_MAX_UNIFORM_BLOCK_SIZE). Shrink the parameter block." << std::endl;
        exit(1);
    }

    glGenBuffers(1, &parameters_ubo);
    glBindBuffer(GL_UNIFORM_BUFFER, parameters_ubo);
    glBufferData(GL_UNIFORM_BUFFER, sizeof(SimulationParameters), nullptr, GL_DYNAMIC_DRAW);

    // binding point 0 is reserved for this block: nothing else is ever bound to it, so this stays valid for the whole run
    glBindBufferBase(GL_UNIFORM_BUFFER, simulation_parameters_binding, parameters_ubo);

    parameters = SimulationParameters{};
    upload_parameters();
}

// The C++ offsets are static_asserted against std140; this checks them against what THIS driver actually does.
void ShaderManager::verify_simulation_parameter_layout()
{
    const std::string probe_source = inject_simulation_parameters(
        "#version 430 core\n"
        "layout(local_size_x = 1) in;\n"
        "layout(std430, binding = 0) buffer Sink { float sink[]; };\n"
        "void main() { sink[0] = grid.spacing.x + level.spacing.x + finer_level.spacing.x; }\n",
        "simulation parameter layout probe");

    GLuint program = createComputeProgram(probe_source, "simulation parameter layout probe");

    std::vector<const char *> names;
    for (const SimulationParameterField &field : simulation_parameter_fields)
        names.push_back(field.glsl_name);

    std::vector<GLuint> indices(names.size());
    std::vector<GLint> offsets(names.size(), -1);

    glGetUniformIndices(program, (GLsizei)names.size(), names.data(), indices.data());

    bool layout_ok = true;

    for (size_t i = 0; i < names.size(); i++)
    {
        if (indices[i] == GL_INVALID_INDEX)
        {
            std::cerr << "SimulationParameters: the driver does not know the member " << names[i] << std::endl;
            layout_ok = false;
            continue;
        }

        glGetActiveUniformsiv(program, 1, &indices[i], GL_UNIFORM_OFFSET, &offsets[i]);

        if ((size_t)offsets[i] != simulation_parameter_fields[i].offset)
        {
            std::cerr << "SimulationParameters: " << names[i] << " is at byte " << offsets[i] << " on the GPU but at byte "
                      << simulation_parameter_fields[i].offset << " in C++" << std::endl;
            layout_ok = false;
        }
    }

    GLint block_size = 0;
    glGetActiveUniformBlockiv(program, glGetUniformBlockIndex(program, "SimulationParameters"), GL_UNIFORM_BLOCK_DATA_SIZE, &block_size);

    if ((size_t)block_size != sizeof(SimulationParameters))
    {
        std::cerr << "SimulationParameters: the GPU block is " << block_size << " bytes, the C++ struct " << sizeof(SimulationParameters) << std::endl;
        layout_ok = false;
    }

    // the multigrid level record (binding points 1 and 2): same struct in both blocks
    const char *level_names[2] = { "level.cells", "level.spacing" };
    const size_t level_offsets[2] = { offsetof(LevelGeometry, cells), offsetof(LevelGeometry, spacing) };
    GLuint level_indices[2];
    glGetUniformIndices(program, 2, level_names, level_indices);

    for (int i = 0; i < 2; i++)
    {
        GLint gpu_offset = -1;

        if (level_indices[i] != GL_INVALID_INDEX)
            glGetActiveUniformsiv(program, 1, &level_indices[i], GL_UNIFORM_OFFSET, &gpu_offset);

        if (gpu_offset < 0 || (size_t)gpu_offset != level_offsets[i])
        {
            std::cerr << "LevelGeometry: " << level_names[i] << " is at byte " << gpu_offset << " on the GPU but at byte " << level_offsets[i] << " in C++" << std::endl;
            layout_ok = false;
        }
    }

    GLint level_block_size = 0;
    glGetActiveUniformBlockiv(program, glGetUniformBlockIndex(program, "LevelGeometryBlock"), GL_UNIFORM_BLOCK_DATA_SIZE, &level_block_size);

    if ((size_t)level_block_size != sizeof(LevelGeometry))
    {
        std::cerr << "LevelGeometry: the GPU block is " << level_block_size << " bytes, the C++ struct " << sizeof(LevelGeometry) << std::endl;
        layout_ok = false;
    }

    glDeleteProgram(program);

    if (!layout_ok)
    {
        std::cerr << "The C++ SimulationParameters (simulation_parameters.hpp) does not match the std140 block of Kernels/common/simulation_parameters.glsl" << " (or LevelGeometry does not match its block)" << std::endl;
        exit(1);
    }
}

void ShaderManager::upload_parameters()
{
    glBindBuffer(GL_UNIFORM_BUFFER, parameters_ubo);
    glBufferSubData(GL_UNIFORM_BUFFER, 0, sizeof(SimulationParameters), &parameters);
}

ShaderManager::ShaderManager()
{
    // must come first: every compute shader below gets this block injected, and the UBO behind it is checked against the C++ layout
    simulation_parameters_glsl = loadFile("Kernels/common/simulation_parameters.glsl");
    create_simulation_parameters_ubo();
    verify_simulation_parameter_layout();

    divergence_compute_program = createComputeShader("Kernels/divergence.comp");
    
    viscosityXProgram = createComputeShader("Kernels/viscosity_vx.comp");
    viscosityYProgram = createComputeShader("Kernels/viscosity_vy.comp");
    viscosityZProgram = createComputeShader("Kernels/viscosity_vz.comp");
    
    advect_vx_Program = createComputeShader("Kernels/advect_vx.comp");
    advect_vy_Program = createComputeShader("Kernels/advect_vy.comp");
    advect_vz_Program = createComputeShader("Kernels/advect_vz.comp");

    multigrid_pressure_residual_calculation_program = createComputeShader("Kernels/Pressure_residual_cal.comp");
    multigrid_pressure_smoother_program = createComputeShader("Kernels/Pressuresmoother.comp");
    
    multigrid_generic_smoother_program = createComputeShader("Kernels/GenericRBGSsmoother.comp");
    multigrid_generic_residual_calculation_program = createComputeShader("Kernels/generic_residual_cal.comp");
    physical_fields_multigrid_generic_restriction_program = createComputeShader("Kernels/physical_fields_Generic_multigrid_restriction.comp");
    multigrid_generic_prolongation_program = createComputeShader("Kernels/Generic_multigrid_prolongation.comp");

    multigrid_residual_generic_restriction_program = createComputeShader("Kernels/multigrid_residual_generic_restriction.comp");
    
    projectionXProgram = createComputeShader("Kernels/projectionX.comp");
    projectionYProgram = createComputeShader("Kernels/projectionY.comp");
    projectionZProgram = createComputeShader("Kernels/projectionZ.comp");

    
    viscosity_LHS_assemble = createComputeShader("Kernels/assemble_viscosity_LHS_momentum.comp");
    viscosity_RHS_assemble = createComputeShader("Kernels/assemble_viscosity_RHS_momentum.comp");
    momentum_wall_assemble = createComputeShader("Kernels/momentum_wall_contribution.comp");
    pressure_gradient_momentum_rhs = createComputeShader("Kernels/add_pressure_gradient_momentum_rhs.comp");

    compute_min_wall_dists_structured_mesh = createComputeShader("Kernels/min_wall_dists.comp");
    compute_blended_coefficients_SST = createComputeShader("Kernels/blended_coefficients_SST.comp");
    k_omega_SST_mu_eff = createComputeShader("Kernels/k_omega_SST_mu_eff.comp");
    assemble_cross_diffusion_SST = createComputeShader("Kernels/assemble_cross_diffusion_term_contribution_for_SST.comp");
    diffusion_k_omega_SST_assemble = createComputeShader("Kernels/assemble_k_omega_diffusion_contribution_for_SST.comp");
    
    time_assemble = createComputeShader("Kernels/assemble_time.comp");                //Generalized kernel for all topologies
    advection_assemble = createComputeShader("Kernels/assemble_advection.comp");      //Generalized kernel for all topologies
    
    assemble_production_k_epsilon_omega = createComputeShader("Kernels/assemble_production_k_epsilon_omega_contribution.comp");
    destruction_k_and_epsilon_or_omega_assemble = createComputeShader("Kernels/assemble_k_and_epsilon_or_omega_destruction_contribution.comp");
    diffusion_k_eps_omega_assemble = createComputeShader("Kernels/assemble_k_eps_omega_diffusion_contribution.comp");

    k_wall_treatment_for_k_omega_model = createComputeShader("Kernels/k_wall_treatment_for_k_omega_model.comp");
    omega_wall_treatment_for_k_omega_model = createComputeShader("Kernels/omega_wall_treatment_for_k_omega_model.comp");
    k_omega_mu_eff = createComputeShader("Kernels/K_omega_mu_eff.comp");
    
    k_wall_treatment_for_k_eps_model = createComputeShader("Kernels/k_wall_treatment_for_k_eps_model.comp");
    eps_wall_treatment_for_k_eps_model = createComputeShader("Kernels/eps_wall_treatment_for_k_eps_model.comp");
    k_eps_mu_eff = createComputeShader("Kernels/K_eps_mu_eff.comp");
    k_eps_initialize = createComputeShader("Kernels/K_eps_initialize.comp");
    k_omega_initialize = createComputeShader("Kernels/K_omega_initialize.comp");

    L2_norm_summation_of_sq = createComputeShader("Kernels/residual_sq_summation_L2.comp");
    difference_sq_summation = createComputeShader("Kernels/difference_sq_summation_L2.comp");
    energy_reduction = createComputeShader("Kernels/energy_reduction.comp");

    reductional_algorithmn_comp = createComputeShader("Kernels/min_max_Reductional_algorithmn.comp");
    final_blend_SSPRK2_program = createComputeShader("Kernels/SSPRK2_blend.comp");
    
    ray_march_program = createComputeShader("Kernels/ray_march.comp");
    field_normalized_slice_program = createComputeShader("Kernels/field_normalized_slice.comp");
    smoke_advection_program = createComputeShader("Kernels/smoke_advect.comp");
    transmittance_program = createComputeShader("Kernels/transmittance.comp");
    
    non_physical_turbulence_quantites_check_program = createComputeShader("Kernels/check_non_physical_turbulence_quantities.comp");
    clamp_to_floor_program = createComputeShader("Kernels/clamp_to_floor.comp");
    add_scaled_field_program = createComputeShader("Kernels/add_scaled_field.comp");

    displayProgram = createShader("Kernels/vertex.vert", "Kernels/fragment.frag");


    // UNIFORMS LOCATIONS









    residual_fine_level_loc = glGetUniformLocation(multigrid_pressure_residual_calculation_program, "fine_level");


    smoother_color_loc = glGetUniformLocation(multigrid_pressure_smoother_program, "color");
    smoother_fine_level_loc = glGetUniformLocation(multigrid_pressure_smoother_program, "fine_level");

    Generic_smoother_color_loc = glGetUniformLocation(multigrid_generic_smoother_program, "color");

    generic_restriction_topology_loc = glGetUniformLocation(physical_fields_multigrid_generic_restriction_program, "topology");

    residual_generic_restriction_topology_loc = glGetUniformLocation(multigrid_residual_generic_restriction_program, "topology");

    generic_prolongation_topology_loc = glGetUniformLocation(multigrid_generic_prolongation_program, "topology");




    reductional_algorithmn_elements_count_loc = glGetUniformLocation(reductional_algorithmn_comp, "elements_count");
    reductional_algorithmn_total_groups_loc = glGetUniformLocation(reductional_algorithmn_comp, "total_groups");
    reductional_algorithmn_min_or_max_loc = glGetUniformLocation(reductional_algorithmn_comp, "min_or_max");
    

    final_blend_SSPRK2_count_loc = glGetUniformLocation(final_blend_SSPRK2_program, "count");

    ray_march_image_height_loc = glGetUniformLocation(ray_march_program, "image_height");
    ray_march_image_width_loc = glGetUniformLocation(ray_march_program, "image_width");
    ray_march_halfWidth_loc = glGetUniformLocation(ray_march_program, "halfWidth");
    ray_march_halfHeight_loc = glGetUniformLocation(ray_march_program, "halfHeight");
    ray_march_cameraPosition_loc = glGetUniformLocation(ray_march_program, "cameraPosition");
    ray_march_cameraForward_loc = glGetUniformLocation(ray_march_program, "cameraForward");
    ray_march_cameraUp_loc = glGetUniformLocation(ray_march_program, "cameraUp");
    ray_march_cameraRight_loc = glGetUniformLocation(ray_march_program, "cameraRight");
    ray_march_volume_width_loc = glGetUniformLocation(ray_march_program, "volume_width");
    ray_march_volume_height_loc = glGetUniformLocation(ray_march_program, "volume_height");
    ray_march_volume_depth_loc = glGetUniformLocation(ray_march_program, "volume_depth");
    ray_march_ds_loc = glGetUniformLocation(ray_march_program, "ds");
    ray_march_field_stride_loc = glGetUniformLocation(ray_march_program, "field_stride");
    ray_march_field_layer_stride_loc = glGetUniformLocation(ray_march_program, "field_layer_stride");
    ray_march_field_x_elements_loc = glGetUniformLocation(ray_march_program, "field_x_elements");
    ray_march_field_y_elements_loc = glGetUniformLocation(ray_march_program, "field_y_elements");
    ray_march_field_z_elements_loc = glGetUniformLocation(ray_march_program, "field_z_elements");
    ray_march_light_x_loc = glGetUniformLocation(ray_march_program, "light_x");
    ray_march_light_y_loc = glGetUniformLocation(ray_march_program, "light_y");
    ray_march_light_z_loc = glGetUniformLocation(ray_march_program, "light_z");
    ray_march_light_intensity_loc = glGetUniformLocation(ray_march_program, "light_intensity");
    ray_march_extinction_total_loc = glGetUniformLocation(ray_march_program, "extinction_total");
    ray_march_extinction_via_scattering_loc = glGetUniformLocation(ray_march_program, "extinction_via_scattering");
    ray_march_for_light_ds_loc = glGetUniformLocation(ray_march_program, "for_light_ds");
    ray_march_mean_cosine_loc = glGetUniformLocation(ray_march_program, "mean_cosine");
    ray_march_physical_field = glGetUniformLocation(ray_march_program, "physical_field");
    ray_march_normalization_mode = glGetUniformLocation(ray_march_program, "normalization_mode");
    ray_march_color_map_type = glGetUniformLocation(ray_march_program, "color_map_type");
    ray_march_asinh_q0 = glGetUniformLocation(ray_march_program, "asinh_q0");
    ray_march_asinh_q_ref = glGetUniformLocation(ray_march_program, "asinh_q_ref");
    ray_march_signed_field = glGetUniformLocation(ray_march_program, "signed_field");
    ray_march_physical_extinction = glGetUniformLocation(ray_march_program, "physical_extinction");

    field_slice_image_width_loc = glGetUniformLocation(field_normalized_slice_program, "image_width");
    field_slice_image_height_loc = glGetUniformLocation(field_normalized_slice_program, "image_height");
    field_slice_cells_x_loc = glGetUniformLocation(field_normalized_slice_program, "cells_x");
    field_slice_cells_y_loc = glGetUniformLocation(field_normalized_slice_program, "cells_y");
    field_slice_cells_z_loc = glGetUniformLocation(field_normalized_slice_program, "cells_z");
    field_slice_topology_loc = glGetUniformLocation(field_normalized_slice_program, "topology");
    field_slice_slice_id_loc = glGetUniformLocation(field_normalized_slice_program, "slice_id");


    light_transmittance_volume_width_loc = glGetUniformLocation(transmittance_program, "volume_width");
    light_transmittance_volume_height_loc = glGetUniformLocation(transmittance_program, "volume_height");
    light_transmittance_volume_depth_loc = glGetUniformLocation(transmittance_program, "volume_depth");
    light_transmittance_for_light_ds_loc = glGetUniformLocation(transmittance_program, "for_light_ds");
    light_transmittance_field_stride_loc = glGetUniformLocation(transmittance_program, "field_stride");
    light_transmittance_field_layer_stride_loc = glGetUniformLocation(transmittance_program, "field_layer_stride");
    light_transmittance_field_x_elements_loc = glGetUniformLocation(transmittance_program, "field_x_elements");
    light_transmittance_field_y_elements_loc = glGetUniformLocation(transmittance_program, "field_y_elements");
    light_transmittance_field_z_elements_loc = glGetUniformLocation(transmittance_program, "field_z_elements");
    light_transmittance_light_x_loc = glGetUniformLocation(transmittance_program, "light_x");
    light_transmittance_light_y_loc = glGetUniformLocation(transmittance_program, "light_y");
    light_transmittance_light_z_loc = glGetUniformLocation(transmittance_program, "light_z");
    light_transmittance_extinction_total_loc = glGetUniformLocation(transmittance_program, "extinction_total");

    fragment_backgroundColor_loc = glGetUniformLocation(displayProgram, "backgroundColor");

    time_assemble_topology = glGetUniformLocation(time_assemble, "topology");
    time_assemble_coarse_assembly = glGetUniformLocation(time_assemble, "coarse_assembly");

    momentum_viscosity_LHS_assemble_topology = glGetUniformLocation(viscosity_LHS_assemble, "topology");
    
    momentum_viscosity_RHS_assemble_topology = glGetUniformLocation(viscosity_RHS_assemble, "topology");

    momentum_wall_assemble_topology = glGetUniformLocation(momentum_wall_assemble, "topology");

    pressure_gradient_momentum_rhs_topology = glGetUniformLocation(pressure_gradient_momentum_rhs, "topology");
    
    advection_assemble_topology = glGetUniformLocation(advection_assemble, "topology");
    advection_assemble_coarse_assembly = glGetUniformLocation(advection_assemble, "coarse_assembly");

    assemble_production_k_epsilon_omega_is_k = glGetUniformLocation(assemble_production_k_epsilon_omega, "is_k");

    destruction_k_and_epsilon_or_omega_assemble_is_k = glGetUniformLocation(destruction_k_and_epsilon_or_omega_assemble, "is_k");

    diffusion_k_eps_omega_assemble_is_eps = glGetUniformLocation(diffusion_k_eps_omega_assemble, "is_eps");

    k_wall_treatment_for_k_eps_model_coarse_assembly = glGetUniformLocation(k_wall_treatment_for_k_eps_model, "coarse_assembly");

    eps_wall_treatment_for_k_eps_model_coarse_assembly = glGetUniformLocation(eps_wall_treatment_for_k_eps_model, "coarse_assembly");

    k_wall_treatment_for_k_omega_model_coarse_assembly = glGetUniformLocation(k_wall_treatment_for_k_omega_model, "coarse_assembly");

    omega_wall_treatment_for_k_omega_model_coarse_assembly = glGetUniformLocation(omega_wall_treatment_for_k_omega_model, "coarse_assembly");






    l2_field_x = glGetUniformLocation(L2_norm_summation_of_sq, "field_x");
    l2_field_y = glGetUniformLocation(L2_norm_summation_of_sq, "field_y");
    l2_field_z = glGetUniformLocation(L2_norm_summation_of_sq, "field_z");
    l2_squared_input = glGetUniformLocation(L2_norm_summation_of_sq, "squared_input");

    energy_reduction_mode = glGetUniformLocation(energy_reduction, "mode");

    diff_sq_field_x = glGetUniformLocation(difference_sq_summation, "field_x");
    diff_sq_field_y = glGetUniformLocation(difference_sq_summation, "field_y");
    diff_sq_field_z = glGetUniformLocation(difference_sq_summation, "field_z");




    assemble_cross_diffusion_SST_ap_only = glGetUniformLocation(assemble_cross_diffusion_SST, "ap_only");

    diffusion_k_omega_SST_assemble_is_k = glGetUniformLocation(diffusion_k_omega_SST_assemble, "is_k");


    clamp_to_floor_element_count = glGetUniformLocation(clamp_to_floor_program, "element_count");
    clamp_to_floor_value = glGetUniformLocation(clamp_to_floor_program, "floor_value");

    add_scaled_field_element_count = glGetUniformLocation(add_scaled_field_program, "element_count");
    add_scaled_field_scale = glGetUniformLocation(add_scaled_field_program, "scale");

}

ShaderManager::~ShaderManager() = default;