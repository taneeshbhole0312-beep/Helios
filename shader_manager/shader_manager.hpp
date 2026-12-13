#pragma once

#include <glad/glad.h>
#include <string>
#include "../simulation_parameters.hpp"

class ShaderManager
{
private:

    // --------------------------------------------------
    // Shader loading / creation
    // --------------------------------------------------

    std::string loadFile(const char* path);

    // Kernels/common/simulation_parameters.glsl, injected right after #version into every compute shader
    std::string simulation_parameters_glsl;
    std::string inject_simulation_parameters(const std::string &source, const char *label);

    GLuint createComputeShader(const char* path);                                   // load + inject + compile + link
    GLuint createComputeProgram(const std::string &source, const char *label);     // compile + link

    // --------------------------------------------------
    // Simulation parameter UBO (binding point 0)
    // --------------------------------------------------

    GLuint parameters_ubo = 0;

    void create_simulation_parameters_ubo();            // checks GL_MAX_UNIFORM_BLOCK_SIZE, binds the UBO to binding point 0
    void verify_simulation_parameter_layout();          // driver's std140 offsets == C++ offsets, or exit

    GLuint createShader(
        const char* vertexPath,
        const char* fragmentPath
    );


public:

    // --------------------------------------------------
    // Simulation parameters: the CPU copy of the UBO every compute shader reads (simulation_parameters.hpp).
    // Change any member, then upload_parameters(): dispatches issued after the upload see the new values.
    // --------------------------------------------------

    static constexpr GLuint simulation_parameters_binding = 0;

    SimulationParameters parameters;

    void upload_parameters();

    // --------------------------------------------------
    // Programs
    // --------------------------------------------------

    GLuint divergence_compute_program;

    GLuint viscosityXProgram;
    GLuint viscosityYProgram;
    GLuint viscosityZProgram;

    GLuint advect_vx_Program;
    GLuint advect_vy_Program;
    GLuint advect_vz_Program;

    GLuint multigrid_pressure_residual_calculation_program;
    GLuint multigrid_pressure_smoother_program;

    GLuint multigrid_generic_residual_calculation_program;
    GLuint multigrid_generic_smoother_program;
    GLuint physical_fields_multigrid_generic_restriction_program;
    GLuint multigrid_generic_prolongation_program;
    
    GLuint multigrid_residual_generic_restriction_program;
    
    GLuint viscosity_LHS_assemble;      // specialized for momentum equations
    GLuint viscosity_RHS_assemble;      // specialized for momentum equations
    GLuint momentum_wall_assemble;      // Spalding wall shear, implicit (aP only), fine AND coarse momentum operators
    GLuint pressure_gradient_momentum_rhs;      // incremental pressure correction: RHS -= grad(p) V on the interior momentum faces
    
    GLuint compute_min_wall_dists_structured_mesh;
    GLuint k_omega_SST_mu_eff;                         // SST mu_eff (mu_t with the a1 limiter and F2)
    GLuint assemble_cross_diffusion_SST;              // SST cross diffusion source of the omega equation
    GLuint compute_blended_coefficients_SST;          // SST blending function F1 field
    GLuint diffusion_k_omega_SST_assemble;                  // k / omega diffusion with the F1-blended sigma_k, sigma_omega (SST model)

    GLuint time_assemble;         //Common / Generalized infra for all topologies
    GLuint advection_assemble;            //Common / Generalized infra for all topologies
    
    GLuint assemble_production_k_epsilon_omega;
    GLuint destruction_k_and_epsilon_or_omega_assemble;
    GLuint diffusion_k_eps_omega_assemble;
    
    // Spalding wall function, one kernel per transported variable (k-epsilon model)
    GLuint k_wall_treatment_for_k_eps_model;             // k in wall cells
    GLuint eps_wall_treatment_for_k_eps_model;           // epsilon in wall cells
    GLuint k_eps_mu_eff;                  // mu_eff = mu + rho C_mu k^2 / eps
    GLuint k_eps_initialize;              // uniform k0, eps0 from reference velocity / turbulence intensity / length scale
    GLuint k_omega_initialize;            // uniform k0, omega0 from reference velocity / turbulence intensity / length scale

    GLuint k_omega_mu_eff;                  // mu_eff = mu + rho * k / omega
    // Spalding wall function, one kernel per transported variable (k-omega model)
    GLuint k_wall_treatment_for_k_omega_model;           // k in wall cells
    GLuint omega_wall_treatment_for_k_omega_model;       // omega in wall cells, and mu_eff (= mu + mu_t_wall) in wall cells

    GLuint L2_norm_summation_of_sq;
    GLuint difference_sq_summation;       // first pass of sum((new - old)^2); later passes use L2_norm_summation_of_sq
    GLuint energy_reduction;              // first pass of the mean flow / turbulent kinetic energy sums (debuggers); later passes use L2_norm_summation_of_sq
    
    GLuint projectionXProgram;
    GLuint projectionYProgram;
    GLuint projectionZProgram;

    GLuint reductional_algorithmn_comp;

    GLuint ray_march_program;
    GLuint field_normalized_slice_program;      // visualises any field (cell / u / v / w) on one slice, normalised by max |field|

    GLuint final_blend_SSPRK2_program;

    GLuint smoke_advection_program;

    GLuint transmittance_program;

    GLuint displayProgram;

    GLuint non_physical_turbulence_quantites_check_program;
    GLuint clamp_to_floor_program;                    // x = max(x, floor) on a scalar field, NaN left untouched
    GLuint add_scaled_field_program;                  // target += scale * source (p += phi, RHS += momentum source)


    // --------------------------------------------------
    // Divergence uniform locations
    // --------------------------------------------------



    // --------------------------------------------------
    // Viscosity VX uniform locations
    // --------------------------------------------------





    // --------------------------------------------------
    // Viscosity VY uniform locations
    // --------------------------------------------------





    // --------------------------------------------------
    // Viscosity VZ uniform locations
    // --------------------------------------------------





    // --------------------------------------------------
    // Advection VX uniform locations
    // --------------------------------------------------





    // --------------------------------------------------
    // Advection VY uniform locations
    // --------------------------------------------------





    // --------------------------------------------------
    // Advection VZ uniform locations
    // --------------------------------------------------






    // --------------------------------------------------
    // Multigrid residual uniform locations
    // --------------------------------------------------


    GLint residual_fine_level_loc;           // true: finest level (RHS scaled by fluid.density / solver.projection_dt)



    // --------------------------------------------------
    // Multigrid smoother uniform locations
    // --------------------------------------------------



    GLint smoother_color_loc;
    GLint smoother_fine_level_loc;           // true: finest level (RHS scaled by fluid.density / solver.projection_dt)

    GLint Generic_smoother_color_loc;

    // --------------------------------------------------
    // Generic multigrid restriction uniform locations
    // --------------------------------------------------

    GLint generic_restriction_topology_loc;

    // --------------------------------------------------
    // Generic multigrid restriction for residual uniform locations
    // --------------------------------------------------

    GLint residual_generic_restriction_topology_loc;

    // --------------------------------------------------
    // Generic multigrid prolongation uniform locations
    // --------------------------------------------------

    GLint generic_prolongation_topology_loc;

    // --------------------------------------------------
    // Pressure projection X uniform locations
    // --------------------------------------------------




    // --------------------------------------------------
    // Pressure projection Y uniform locations
    // --------------------------------------------------




    // --------------------------------------------------
    // Pressure projection Z uniform locations
    // --------------------------------------------------




    // --------------------------------------------------
    // reductional algo uniform locations
    // --------------------------------------------------

    GLint reductional_algorithmn_elements_count_loc;
    GLint reductional_algorithmn_total_groups_loc;
    GLint reductional_algorithmn_min_or_max_loc;


    // --------------------------------------------------
    // SSPRK2 uniform locations
    // --------------------------------------------------

    GLint final_blend_SSPRK2_count_loc;


    // --------------------------------------------------
    // Ray marching uniform locations
    // --------------------------------------------------

    GLint ray_march_image_height_loc;
    GLint ray_march_image_width_loc;
    GLint ray_march_halfWidth_loc;
    GLint ray_march_halfHeight_loc;
    GLint ray_march_cameraPosition_loc;
    GLint ray_march_cameraForward_loc;
    GLint ray_march_cameraUp_loc;
    GLint ray_march_cameraRight_loc;
    GLint ray_march_volume_width_loc;
    GLint ray_march_volume_height_loc;
    GLint ray_march_volume_depth_loc;
    GLint ray_march_ds_loc;
    GLint ray_march_field_stride_loc;
    GLint ray_march_field_layer_stride_loc;
    GLint ray_march_field_x_elements_loc;
    GLint ray_march_field_y_elements_loc;
    GLint ray_march_field_z_elements_loc;
    GLint ray_march_light_x_loc;
    GLint ray_march_light_y_loc;
    GLint ray_march_light_z_loc;
    GLint ray_march_light_intensity_loc;
    GLint ray_march_extinction_total_loc;
    GLint ray_march_extinction_via_scattering_loc;
    GLint ray_march_for_light_ds_loc;
    GLint ray_march_mean_cosine_loc;
    GLint ray_march_physical_field;             // false: smoke, true: physical field
    GLint ray_march_normalization_mode;         // NormalizationMode
    GLint ray_march_color_map_type;             // ColorMapType
    GLint ray_march_asinh_q0;
    GLint ray_march_asinh_q_ref;
    GLint ray_march_signed_field;
    GLint ray_march_physical_extinction;

    GLint field_slice_image_width_loc;
    GLint field_slice_image_height_loc;
    GLint field_slice_cells_x_loc;
    GLint field_slice_cells_y_loc;
    GLint field_slice_cells_z_loc;
    GLint field_slice_topology_loc;
    GLint field_slice_slice_id_loc;


    // --------------------------------------------------
    // Smoke advection uniform locations
    // --------------------------------------------------




    // --------------------------------------------------
    // Transmittance uniform locations
    // --------------------------------------------------

    GLint light_transmittance_volume_width_loc;
    GLint light_transmittance_volume_height_loc;
    GLint light_transmittance_volume_depth_loc;

    GLint light_transmittance_for_light_ds_loc;

    GLint light_transmittance_field_stride_loc;
    GLint light_transmittance_field_layer_stride_loc;

    GLint light_transmittance_field_x_elements_loc;
    GLint light_transmittance_field_y_elements_loc;
    GLint light_transmittance_field_z_elements_loc;

    GLint light_transmittance_light_x_loc;
    GLint light_transmittance_light_y_loc;
    GLint light_transmittance_light_z_loc;

    GLint light_transmittance_extinction_total_loc;

    //--------------------------------------------------
    // Fragment
    //-----------------------------------------------
    GLint fragment_backgroundColor_loc;

    //--------------------------------------------------
    // Time coefficients assemble
    //--------------------------------------------------

    GLint time_assemble_topology;
    GLint time_assemble_coarse_assembly;

    //--------------------------------------------------
    // viscosity LHS coefficients assemble
    //--------------------------------------------------

    GLint momentum_viscosity_LHS_assemble_topology;

    //--------------------------------------------------
    // viscosity RHS assemble
    //--------------------------------------------------

    GLint momentum_viscosity_RHS_assemble_topology;

    //--------------------------------------------------
    // momentum wall function (implicit, aP only)
    //--------------------------------------------------

    GLint momentum_wall_assemble_topology;

    //--------------------------------------------------
    // pressure gradient of the momentum predictor (RHS only)
    //--------------------------------------------------

    GLint pressure_gradient_momentum_rhs_topology;

    //--------------------------------------------------
    // advection assemble
    //--------------------------------------------------

    GLint advection_assemble_topology;
    GLint advection_assemble_coarse_assembly;   // true: coarse level, always first-order upwind

    //--------------------------------------------------
    // Pk assemble
    //--------------------------------------------------

    GLint assemble_production_k_epsilon_omega_is_k;

    //--------------------------------------------------
    // K destruction assemble
    //--------------------------------------------------

    GLint destruction_k_and_epsilon_or_omega_assemble_is_k;
    
    //--------------------------------------------------
    // K_eps Diffusion assemble
    //--------------------------------------------------
    GLint diffusion_k_eps_omega_assemble_is_eps;                //Diffs in k and epsilon for k epsilon model

    //--------------------------------------------------
    // k_wall_treatment_for_k_eps_model (Spalding)
    //--------------------------------------------------
    GLint k_wall_treatment_for_k_eps_model_coarse_assembly;

    //--------------------------------------------------
    // eps_wall_treatment_for_k_eps_model (Spalding)
    //--------------------------------------------------
    GLint eps_wall_treatment_for_k_eps_model_coarse_assembly;

    //--------------------------------------------------
    // k_wall_treatment_for_k_omega_model (Spalding)
    //--------------------------------------------------
    GLint k_wall_treatment_for_k_omega_model_coarse_assembly;

    //--------------------------------------------------
    // omega_wall_treatment_for_k_omega_model (Spalding)
    //--------------------------------------------------
    GLint omega_wall_treatment_for_k_omega_model_coarse_assembly;


    //--------------------------------------------------
    // K eps mu_eff update
    //--------------------------------------------------

    //--------------------------------------------------
    // K omega mu_eff update
    //--------------------------------------------------

    //--------------------------------------------------
    // K eps omega initialization
    //--------------------------------------------------


    //--------------------------------------------------
    // residual sq summation L2 norm
    //--------------------------------------------------
    GLint l2_field_x;
    GLint l2_field_y;
    GLint l2_field_z;
    GLint l2_squared_input;

    GLint energy_reduction_mode;

    //--------------------------------------------------
    // difference sq summation (nonlinear convergence)
    //--------------------------------------------------
    GLint diff_sq_field_x;
    GLint diff_sq_field_y;
    GLint diff_sq_field_z;

    //-----------------------------------------------------------------------------
    // Minimum distance to walls for a structured mesh computation kernel uniforms
    //-----------------------------------------------------------------------------

    //--------------------------------------------------
    // SST blended coefficient (F1) field
    //--------------------------------------------------


    GLint assemble_cross_diffusion_SST_ap_only;

    //--------------------------------------------------
    // k / omega diffusion assembly for the SST model
    //--------------------------------------------------
    GLint diffusion_k_omega_SST_assemble_is_k;
    
    //--------------------------------------------------
    // negative turbulence quantites check
    //--------------------------------------------------

    //--------------------------------------------------
    // positivity floor of a scalar field
    //--------------------------------------------------
    GLint clamp_to_floor_element_count;
    GLint clamp_to_floor_value;

    //--------------------------------------------------
    // target += scale * source
    //--------------------------------------------------
    GLint add_scaled_field_element_count;
    GLint add_scaled_field_scale;

    // --------------------------------------------------
    // Constructor / destructor
    // --------------------------------------------------

    ShaderManager();

    ~ShaderManager();
};