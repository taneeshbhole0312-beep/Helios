#pragma once

#include <glad/glad.h>
#include <vector>

#include "../configuration.hpp"
#include "../Linear_systems/LinearSystem.hpp"
#include "../Linear_systems/multigrid_hierarchy.hpp"
#include "../shader_manager/shader_manager.hpp"

// The three staggered component buffers of a vector field (a velocity, a momentum source, ...). 0 = no buffer.
struct staggered_vector_field
{
    GLuint u = 0;
    GLuint v = 0;
    GLuint w = 0;
};

//=================================================================================================================================
// TRANSPORT ASSEMBLER: the matrix parts every transport equation shares (u, v, w, k, epsilon / omega)
//
//   * owns the ONE stencil + RHS all systems are assembled into, one after another: assemble, solve, then assemble the next
//   * time and advection contributions, fine and coarse levels
//   * sums of squares of a field, or of the change of a field (nonlinear convergence)
//
// It knows no equation: the caller passes the system and the advecting velocity.
// solver.dt, solver.temporal_scheme, solver.convection_scheme, solver.flux_limiter and fluid.density: simulation parameter block.
//=================================================================================================================================
class TransportAssembler
{
    private:
        // one reduction chain sized for (cells_x + 1) x (cells_y + 1) x (cells_z + 1): every level is at least as large as
        // the same level of any topology (cell, x/y/z face), so all fields share it
        std::vector <GLuint> nonlinear_reduction_chain;

        // final scalars gathered on the GPU, read back with ONE transfer
        GLuint nonlinear_reduction_results;

        GLuint create_SSBO(const std::vector<float> &data);

    public:
        static constexpr int reduction_slot_count = 10;

        const MultigridHierarchy &hierarchy;      // owned by the caller, outlives this object
        ShaderManager &shadermanager;
        configuration &config;

        common_stencil coefficients_stencil;

        TransportAssembler(const MultigridHierarchy &hierarchy_in, ShaderManager &shadermanager_in, configuration &config_in);

        void clear_coefficients(StencilOperator &stencil);

        // FINE LEVEL
        void add_time_contribution(LinearSystem &linear_system);
        void add_advection_contribution(LinearSystem &linear_system, const staggered_vector_field &advecting_velocity);

        // COARSE LEVELS
        void add_time_contribution(int level_index, fieldTopology topology, StencilOperator &coefficients_at_coarse_level, Levels_info &level_info);
        void add_advection_contribution(int level_index, const staggered_vector_field &advecting_velocity, fieldTopology topology, StencilOperator &coefficients_at_coarse_level, Levels_info &level_info);

        // sum over the field of (new - old)^2 (old_field != 0) or new^2 (old_field == 0), final scalar -> results[slot]
        void reduce_sum_of_squares(GLuint new_field, GLuint old_field, int field_x, int field_y, int field_z, int result_slot);

        // the ONLY CPU transfer of a convergence check
        void read_reduction_results(float (&sums)[reduction_slot_count]);
};
