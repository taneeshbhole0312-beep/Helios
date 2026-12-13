// ============================================================================================================================
// SHARED SIMULATION PARAMETERS (injected by ShaderManager right after #version in EVERY compute shader: do not include by hand)
//
// C++ mirror: simulation_parameters.hpp. The two declarations must stay identical, member for member and in the same order;
// the C++ side static_asserts the std140 offsets and ShaderManager compares them with the driver's offsets at start-up.
// Only int / float / ivec3 / vec3 members, every ivec3 / vec3 followed by an explicit pad. No bool (4 bytes in std140, 1 in C++).
// ============================================================================================================================

// enum values (the C++ enums in configuration.hpp, static_asserted against these numbers)
const int TEMPORAL_BACKWARD_EULER = 0;
const int TEMPORAL_BDF2 = 1;

const int CONVECTION_UPWIND = 0;
const int CONVECTION_SECOND_ORDER_DEFERRED = 1;

const int LIMITER_NONE = 0;
const int LIMITER_MINMOD = 1;
const int LIMITER_VAN_LEER = 2;
const int LIMITER_SUPERBEE = 3;

const int MODEL_K_EPSILON = 0;
const int MODEL_K_OMEGA = 1;
const int MODEL_K_OMEGA_SST = 2;

// One multigrid level of one field topology (C++: LevelGeometry, built by MultigridHierarchy).
//   cells   : DOF counts of this topology on this level (cell centred = cell counts, x-face = cells_x + 1, ...)
//   spacing : dx, dy, dz of this level
struct LevelGeometry
{
    ivec3 cells;
    int pad_cells;                  // padding, never read
    vec3 spacing;
    float pad_spacing;              // padding, never read
};

// Finest grid of the current run. Starts EXACTLY like LevelGeometry (grid.cells / grid.spacing).
struct GridParameters
{
    ivec3 cells;
    int pad_cells;                  // padding, never read
    vec3 spacing;
    float pad_spacing;              // padding, never read
    vec3 length;                    // domain size
    float pad_length;               // padding, never read
};

struct FluidParameters
{
    float density;
    float dynamic_viscosity;
};

struct SolverParameters
{
    float dt;                       // momentum / turbulence time step (explicit solver: the stage dt)
    float projection_dt;            // pressure correction and projection
    int temporal_scheme;
    int convection_scheme;          // finest level; coarse levels are always upwind
    int flux_limiter;
};

struct TurbulenceParameters
{
    int eddy_viscosity_model;
    float spalding_wall_smoothness;
    int laminar_walls;              // 1: pure laminar no-slip wall term
    float reference_velocity;
    float turbulence_intensity;
    float turbulence_length_scale;
};

layout(std140, binding = 0) uniform SimulationParameters
{
    GridParameters grid;
    FluidParameters fluid;
    SolverParameters solver;
    TurbulenceParameters turbulence;
};

// ----------------------------------------------------------------------------------------------------------------------------
// MULTIGRID LEVEL GEOMETRY: one record bound per dispatch (MultigridHierarchy::bind_level_geometry), never set as uniforms.
//   level       (binding 1): the level this dispatch works on (transfers: the COARSE level)
//   finer_level (binding 2): restriction / prolongation only: the next FINER level
// ----------------------------------------------------------------------------------------------------------------------------
layout(std140, binding = 1) uniform LevelGeometryBlock
{
    LevelGeometry level;
};

layout(std140, binding = 2) uniform FinerLevelGeometryBlock
{
    LevelGeometry finer_level;
};
