#pragma once

#include "../Linear_systems/multigrid_hierarchy.hpp"
#include "../Momentum_solver/transport_assembler.hpp"       // staggered_vector_field

// Perturbed tanh shear layer (the same equations, coordinates and indexing as explicit_simulation::MAC_vx_grid / MAC_vy_grid / MAC_vz_grid),
// built on the CPU and uploaded into the given u / v / w buffers. Wall-normal faces stay 0.
void initialize_shear_layer(const MultigridHierarchy &hierarchy, const staggered_vector_field &velocity);
