#pragma once

#include <cstddef>
#include <cstdint>
#include <type_traits>
#include "configuration.hpp"

//=================================================================================================================================
// SIMULATION PARAMETERS: the single source of truth for every run-level value the compute kernels read.
//
// GPU side: Kernels/common/simulation_parameters.glsl declares the SAME block as
//
//     layout(std140, binding = 0) uniform SimulationParameters { GridParameters grid; FluidParameters fluid; ... };
//
// and ShaderManager injects that file right after the #version line of every compute shader, so any kernel can read
// grid.cells.x, fluid.density, solver.dt, turbulence.spalding_wall_smoothness, ... directly.
//
// CPU side: ShaderManager::parameters holds this struct; ShaderManager::upload_parameters() copies it into the one UBO (binding
// point 0). Change a value -> upload -> every later dispatch sees it. No shader is ever recompiled for a value change.
//
// Only RUN-LEVEL values live here. Multigrid LEVEL geometry has its own UBO (MultigridHierarchy: one LevelGeometry record per level and
// topology, bound per dispatch at binding points 1 and 2). Switches (red / black colour, topology, is_k, coarse_assembly, ...) and
// reduction sizes stay ordinary per-dispatch uniforms.
//
// std140 LAYOUT (do not trust "same member types" to mean "same layout"): members are 4-byte int32 / float or 3-component
// int3 / float3 (each followed by an explicit pad member), no bool (a GLSL bool is 4 bytes in std140, a C++ bool is 1); every nested struct starts on, and is padded to, a
// 16-byte boundary in std140. alignas(16) gives the C++ structs exactly that start and padding. The static_asserts at the end pin
// every offset to its std140 value; ShaderManager additionally asks the driver for the real offsets at start-up and refuses to
// run if any of them differs.
//=================================================================================================================================

//------------------------------------------------------------------------- 3-component members
// std140: an ivec3 / vec3 starts on a 16-byte boundary and is 12 bytes long. The 4 bytes after it are padding: ALWAYS write the
// pad member explicitly so the C++ offsets match.
struct int3   { int32_t x, y, z; };
struct float3 { float x, y, z; };

// ONE multigrid level of ONE field topology (Kernels/common/simulation_parameters.glsl: LevelGeometry).
//   cells   : DOF counts of this topology on this level (cell centred = cell counts, x-face = cells_x + 1, ...)
//   spacing : dx, dy, dz of this level (the same for every topology of the level)
// 32 bytes. GridParameters below STARTS with the same two members, so the same kernel code reads either one.
struct alignas(16) LevelGeometry
{
    int3 cells;
    int32_t pad_cells;                          // std140 padding, never read
    float3 spacing;
    float pad_spacing;                          // std140 padding, never read
};

struct alignas(16) GridParameters               // finest grid of the current run: LevelGeometry of the cell-centred level 0 + domain size
{
    int3 cells;                                 // cell counts
    int32_t pad_cells;                          // std140 padding, never read
    float3 spacing;                             // dx, dy, dz
    float pad_spacing;                          // std140 padding, never read
    float3 length;                              // domain size (WIDTH, HEIGHT, DEPTH)
    float pad_length;                           // std140 padding, never read
};

struct alignas(16) FluidParameters
{
    float density;
    float dynamic_viscosity;
};

struct alignas(16) SolverParameters
{
    float dt;                                   // time step of the momentum / turbulence equations (explicit solver: the stage dt)
    float projection_dt;                        // dt of the pressure correction AND the projection (pressure_projection_dt)
    int32_t temporal_scheme;                    // TemporalScheme
    int32_t convection_scheme;                  // ConvectionScheme of the finest level (coarse levels are always upwind)
    int32_t flux_limiter;                       // FluxLimiter
};

struct alignas(16) TurbulenceParameters
{
    int32_t eddy_viscosity_model;               // eddy_viscosity_model
    float spalding_wall_smoothness;
    int32_t laminar_walls;                      // 1: pure laminar no-slip wall term, Spalding never evaluated (steady / MMS)
    float reference_velocity;                   // k / epsilon / omega initial condition
    float turbulence_intensity;
    float turbulence_length_scale;
};

struct alignas(16) SimulationParameters
{
    GridParameters grid;
    FluidParameters fluid;
    SolverParameters solver;
    TurbulenceParameters turbulence;
};

// grid, fluid and solver from a run's configuration. solver.dt / projection_dt start at dt_max; the explicit solver overwrites
// them every frame. turbulence starts zeroed: the RANS and steady runs fill it in.
inline SimulationParameters make_simulation_parameters(const configuration &config)
{
    SimulationParameters parameters{};

    parameters.grid.cells = { config.cells_x, config.cells_y, config.cells_z };
    parameters.grid.spacing = { config.cell_side_x, config.cell_side_y, config.cell_side_z };
    parameters.grid.length = { config.WIDTH, config.HEIGHT, config.DEPTH };

    parameters.fluid.density = config.density;
    parameters.fluid.dynamic_viscosity = config.dynamic_viscosity;

    parameters.solver.dt = config.dt_max;
    parameters.solver.projection_dt = config.dt_max;
    parameters.solver.temporal_scheme = int32_t(config.temporal_scheme);
    parameters.solver.convection_scheme = int32_t(config.advection_scheme);
    parameters.solver.flux_limiter = int32_t(config.flux_limiter);

    return parameters;
}

//------------------------------------------------------------------------- one (GLSL name, byte offset) row per member, used by
//                                                                          ShaderManager to compare against the driver's layout
struct SimulationParameterField
{
    const char *glsl_name;
    size_t offset;
};

#define HELIOS_PARAMETER_FIELD(block, type, member) { #block "." #member, offsetof(SimulationParameters, block) + offsetof(type, member) }

inline constexpr SimulationParameterField simulation_parameter_fields[] =
{
    HELIOS_PARAMETER_FIELD(grid, GridParameters, cells),
    HELIOS_PARAMETER_FIELD(grid, GridParameters, spacing),
    HELIOS_PARAMETER_FIELD(grid, GridParameters, length),
    HELIOS_PARAMETER_FIELD(fluid, FluidParameters, density),
    HELIOS_PARAMETER_FIELD(fluid, FluidParameters, dynamic_viscosity),
    HELIOS_PARAMETER_FIELD(solver, SolverParameters, dt),
    HELIOS_PARAMETER_FIELD(solver, SolverParameters, projection_dt),
    HELIOS_PARAMETER_FIELD(solver, SolverParameters, temporal_scheme),
    HELIOS_PARAMETER_FIELD(solver, SolverParameters, convection_scheme),
    HELIOS_PARAMETER_FIELD(solver, SolverParameters, flux_limiter),
    HELIOS_PARAMETER_FIELD(turbulence, TurbulenceParameters, eddy_viscosity_model),
    HELIOS_PARAMETER_FIELD(turbulence, TurbulenceParameters, spalding_wall_smoothness),
    HELIOS_PARAMETER_FIELD(turbulence, TurbulenceParameters, laminar_walls),
    HELIOS_PARAMETER_FIELD(turbulence, TurbulenceParameters, reference_velocity),
    HELIOS_PARAMETER_FIELD(turbulence, TurbulenceParameters, turbulence_intensity),
    HELIOS_PARAMETER_FIELD(turbulence, TurbulenceParameters, turbulence_length_scale),
};

#undef HELIOS_PARAMETER_FIELD

//------------------------------------------------------------------------- compile-time std140 layout checks
static_assert(sizeof(int32_t) == 4 && sizeof(float) == 4, "std140 scalars are 4 bytes");
static_assert(std::is_standard_layout_v<SimulationParameters> && std::is_trivially_copyable_v<SimulationParameters>, "uploaded byte for byte");

// std140: a struct member is aligned to 16 and its size is rounded up to a multiple of 16
static_assert(alignof(GridParameters) == 16 && alignof(FluidParameters) == 16 && alignof(SolverParameters) == 16 && alignof(TurbulenceParameters) == 16);

static_assert(sizeof(int3) == 12 && sizeof(float3) == 12, "3 x 4 bytes, no padding inside");
static_assert(offsetof(LevelGeometry, cells) == 0 && offsetof(LevelGeometry, spacing) == 16 && sizeof(LevelGeometry) == 32 && alignof(LevelGeometry) == 16);
static_assert(offsetof(GridParameters, cells) == 0 && offsetof(GridParameters, spacing) == 16 && offsetof(GridParameters, length) == 32);
static_assert(sizeof(GridParameters) == 48);
static_assert(offsetof(GridParameters, cells) == offsetof(LevelGeometry, cells) && offsetof(GridParameters, spacing) == offsetof(LevelGeometry, spacing), "grid starts like a LevelGeometry");

static_assert(offsetof(FluidParameters, density) == 0 && offsetof(FluidParameters, dynamic_viscosity) == 4);
static_assert(sizeof(FluidParameters) == 16);                                   //  8 -> 16

static_assert(offsetof(SolverParameters, dt) == 0 && offsetof(SolverParameters, projection_dt) == 4);
static_assert(offsetof(SolverParameters, temporal_scheme) == 8 && offsetof(SolverParameters, convection_scheme) == 12 && offsetof(SolverParameters, flux_limiter) == 16);
static_assert(sizeof(SolverParameters) == 32);                                  // 20 -> 32

static_assert(offsetof(TurbulenceParameters, eddy_viscosity_model) == 0 && offsetof(TurbulenceParameters, spalding_wall_smoothness) == 4);
static_assert(offsetof(TurbulenceParameters, laminar_walls) == 8 && offsetof(TurbulenceParameters, reference_velocity) == 12);
static_assert(offsetof(TurbulenceParameters, turbulence_intensity) == 16 && offsetof(TurbulenceParameters, turbulence_length_scale) == 20);
static_assert(sizeof(TurbulenceParameters) == 32);                              // 24 -> 32

static_assert(offsetof(SimulationParameters, grid) == 0 && offsetof(SimulationParameters, fluid) == 48);
static_assert(offsetof(SimulationParameters, solver) == 64 && offsetof(SimulationParameters, turbulence) == 96);
static_assert(sizeof(SimulationParameters) == 128);

// the enums travel as ints: these values are hard-wired in Kernels/common/simulation_parameters.glsl
static_assert(int(TemporalScheme::BACKWARD_EULER) == 0 && int(TemporalScheme::BDF2) == 1);
static_assert(int(ConvectionScheme::UPWIND) == 0 && int(ConvectionScheme::SECOND_ORDER_DEFERRED) == 1);
static_assert(int(FluxLimiter::NONE) == 0 && int(FluxLimiter::MINMOD) == 1 && int(FluxLimiter::VAN_LEER) == 2 && int(FluxLimiter::SUPERBEE) == 3);
static_assert(int(eddy_viscosity_model::K_EPSILON) == 0 && int(eddy_viscosity_model::K_OMEGA) == 1 && int(eddy_viscosity_model::K_OMEGA_SST) == 2);
