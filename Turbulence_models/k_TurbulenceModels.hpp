#pragma once

#include <memory>
#include "../Momentum_solver/transport_assembler.hpp"
#include "../Momentum_solver/implicit_momentum_solver.hpp"

class k_TurbulenceModels
{
    private:
        TransportAssembler &transport;          // shared stencil, time and advection contributions
        ImplicitMomentumSolver &momentum;       // reads the velocity, writes mu_eff
        const eddy_viscosity_model model;

        // C++ side of the model choice (which kernels to dispatch, SST allocations); the kernels read turbulence.eddy_viscosity_model
        bool is_SST() const { return model == eddy_viscosity_model::K_OMEGA_SST; }
        bool is_omega_based() const { return model != eddy_viscosity_model::K_EPSILON; }

        class SST_additions
        {
            private:
                k_TurbulenceModels &k_model;

                //COARSE LEVEL FUNCTIONS REQUIRED
                void compute_blended_coefficient_field(int level_index, GLuint wall_dists_ssbo_for_coarse_level, GLuint blended_coefficient_at_coarse_level, GLuint k_field_at_coarse_level, GLuint omega_field_at_coarse_level); 

                void compute_structured_mesh_cell_min_dists(int level_index, GLuint wall_dists_ssbo_for_coarse_level);

            public:
                GLuint min_wall_dists;
                GLuint blended_coefficient;     // This is the field for the value of F1 across the domain
                std::vector <GLuint> blended_coefficient_hierarchy;
                std::vector <GLuint> min_wall_dists_hierarchy;

                SST_additions(k_TurbulenceModels &k_model_in);

                void compute_structured_mesh_cell_min_dists();
                void compute_blended_coefficient_field(GLuint omega_field);    
                void assemble_cross_diffusion_contribution();
                // coarse multigrid level: only the diagonal (Patankar) part of the cross diffusion, from the restricted old k / omega / F1 of that level
                void assemble_cross_diffusion_diagonal_coarse(int level_index, GLuint k_coarse, GLuint omega_coarse, GLuint F1_coarse, GLuint aP_coarse, GLuint unused_rhs);
                void assemble_coarse_level_hierarchy_blended_coefficient(std::vector <GLuint> &destruction_variable_hierarchy);

                void SST_preprocessing(GLuint &omega_field, std::vector <GLuint> &destruction_variable_hierarchy);
        };

        //Private helper    
        GLuint create_SSBO(const std::vector<float> &data);

        // x = max(x, floor_value) over the first element_count floats of a scalar field SSBO (NaN is left untouched, see Kernels/clamp_to_floor.comp)
        void clamp_field_to_floor(GLuint field, int element_count, float floor_value);

        //FINEST LEVEL CONTRIBUTIONS FOR K EQUATION 
        //transient and advective contributions are made via shared functions of TransportAssembler
        void assemble_diffusion_contribution_k();

        void assemble_destruction_contribution_k(GLuint &destruction_variable);
        void assemble_production_contribution_k(GLuint &destruction_variable);
        
        //COARSER LEVEL OVERLOADED FUNCTION FOR THE SPECIALIZED (HARMONIC INTERPOLATION BASED) DIFFUSION CONTRIBUTION FOR K EQUATION
        void assemble_diffusion_contribution_k(int level_index, StencilOperator &coefficients_at_coarse_level, GLuint mu_eff_at_coarse_level, GLuint blended_coefficient_at_coarse_level);     // blended_coefficient_at_coarse_level: F1 restricted to this level, only read when is_SST

        //COARSER LEVEL OVERLOADED FUNCTION FOR THE DESTRUCTION CONTRIBUTION OF THE K EQUATION (no production on coarse levels)
        void assemble_destruction_contribution_k(int level_index, StencilOperator &coefficients_at_coarse_level, GLuint k_at_coarse_level, GLuint destruction_variable_at_coarse_level);

        //WALL TREATMENT (SPALDING) OF k, ONE FUNCTION PER MODEL: WRITES k IN EVERY WALL CELL AND PINS THE k FINE ROW IN THE SHARED STENCIL SET
        void apply_k_wall_treatment_for_k_eps_model();
        void apply_k_wall_treatment_for_k_omega_model();

        //COARSER LEVEL OVERLOADS: HOMOGENEOUS CORRECTION CONDITION (e = 0) ON THE WALL ROWS OF THE COARSE K OPERATOR
        void apply_k_wall_treatment_for_k_eps_model(int level_index, StencilOperator &coefficients_at_coarse_level);
        void apply_k_wall_treatment_for_k_omega_model(int level_index, StencilOperator &coefficients_at_coarse_level);

        public:
            // k and epsilon / omega at the START of the nonlinear iteration (filled by RANS::store_nonlinear_iterate)
            GLuint previous_iterate_k;
            GLuint previous_iterate_destruction_variable;

            std::vector <GLuint> k_hierarchy;
            LinearSystem KSystem;
            std::unique_ptr <SST_additions> sst;          //null ptr when non-SST model is selected

            k_TurbulenceModels(TransportAssembler &transport, ImplicitMomentumSolver &momentum, eddy_viscosity_model model);       // also set turbulence.eddy_viscosity_model to the same model (simulation parameter block)

            GLuint &k_field();

            //Final one liner callers
            void construct_K_equation(GLuint &destruction_variable);
            void construct_K_equation_hierarchy(std::vector <GLuint> &destruction_variable_hierarchy);

            class destruction_variable
            {
                private:
                    k_TurbulenceModels &k_model;

                    //transient and advective contributions are made via shared functions of TransportAssembler
                    void assemble_diffusion_contribution_destruction_variable();

                    void assemble_destruction_contribution_destruction_variable();
                    void assemble_production_contribution_destruction_variable();

                    //COARSER LEVEL OVERLOADED FUNCTION FOR THE SPECIALIZED (HARMONIC INTERPOLATION BASED) DIFFUSION CONTRIBUTION FOR K EQUATION
                    void assemble_diffusion_contribution_destruction_variable(int level_index, StencilOperator &coefficients_at_coarse_level, GLuint mu_eff_at_coarse_level, GLuint blended_coefficient_at_coarse_level);     // blended_coefficient_at_coarse_level: F1 restricted to this level, only read when is_SST

                    //COARSER LEVEL OVERLOADED FUNCTION FOR THE DESTRUCTION CONTRIBUTION OF THE DESTRUCTION VARIABLE EQUATION (no production on coarse levels)
                    void assemble_destruction_contribution_destruction_variable(int level_index, StencilOperator &coefficients_at_coarse_level, GLuint k_at_coarse_level, GLuint destruction_variable_at_coarse_level);

                    //WALL TREATMENT (SPALDING), ONE FUNCTION PER TRANSPORTED VARIABLE (the k wall functions live in k_TurbulenceModels):
                    //WRITES THE VARIABLE IN EVERY WALL CELL AND PINS THAT VARIABLE'S FINE ROW IN THE SHARED STENCIL SET
                    void apply_eps_wall_treatment_for_k_eps_model();      //epsilon of the k-epsilon model
                    void apply_omega_wall_treatment_for_k_omega_model();  //omega of the k-omega model (also prescribes mu_eff in the wall cells)

                    //COARSER LEVEL OVERLOADS: HOMOGENEOUS CORRECTION CONDITION (e = 0) ON THE WALL ROWS OF THAT VARIABLE'S COARSE OPERATOR
                    void apply_eps_wall_treatment_for_k_eps_model(int level_index, StencilOperator &coefficients_at_coarse_level);
                    void apply_omega_wall_treatment_for_k_omega_model(int level_index, StencilOperator &coefficients_at_coarse_level);

                    
                public:
                    LinearSystem destruction_variable_system;

                    destruction_variable(k_TurbulenceModels &k_model);
                    
                    // Restricted old k and old epsilon (cell centered), 0-based: [0] = N/2, [1] = N/4, ...
                    std::vector <GLuint> destruction_variable_hierarchy;
                    void restrict_k_and_destruction_variable();       // RESTRICTS ALL THE WAY TO THE LAST LEVELS

                    // reference velocity, intensity, length scale: turbulence.* of the simulation parameter block (set and uploaded first).
                    // returns false (and changes nothing) if the turbulence length scale is not a positive number
                    bool initialize_k_epsilon_RANS_fields();

                    // same as above for k-omega (K_omega_initialize.comp); ends with the omega wall treatment and mu_eff = mu + rho k / omega
                    bool initialize_k_omega_RANS_fields();

                    // wall distances, then the k-omega initialization above
                    bool initialize_k_omega_SST_RANS_fields();

                    GLuint &destruction_variable_field();

                    // x = max(x, tiny positive floor) on k AND on the destruction variable (omega / epsilon). Call right after a linear solve of k or of the
                    // destruction variable, BEFORE anything reads them: it removes the rounding-level negative values the multigrid leaves in near-zero regions.
                    // NaN is not repaired (the monitors must still see it).
                    void enforce_positivity();

                    // SST: F1 blending field on every level, from the restricted k and omega
                    void prepare_SST_blending();

                    // for models without one of the optional steps in the RANS model table (RANS.cpp)
                    void no_extra_step() {}

                    //Final one liner callers
                    void construct_destruction_variable_equation();
                    void construct_destruction_variable_equation_hierarchy();

                    //mu_eff = mu + rho C_mu k^2 / eps   (from the current k and eps fields)
                    void update_mu_eff_k_eps();

                    //mu_eff = mu + rho * k / omega
                    void update_mu_eff_k_omega();

                    //mu_eff is limited by formulated limiters
                    void update_mu_eff_k_omega_SST();
                };
};
