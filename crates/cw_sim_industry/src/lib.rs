//! Micro-voxel components (ADR 0010): a local 32^3 grid of 1 mm (or 1 cm) cells is compiled
//! into a reduced-order black box (port conductance matrix, lumped thermal network with Joule
//! heat, light and a fuse, exact mass) plus a baked surface mesh, so the industry runs a
//! component in microseconds per tick and never touches its cells again. Compiled components
//! are placed in the world ([`MicroDeviceWorld`]), powered by generator buses or a bench
//! battery, wired into circuits, and saved with the world. A device with a trip point opens like
//! a switch once its hot spot gets there and closes again 30 K below. [`compile_tool`] reads the
//! same grid as a hand tool.

mod bench;
mod blueprints;
mod circuit_net;
mod device_save;
mod error;
mod fnv;
mod micro_compile;
mod micro_grid;
mod micro_mesh;
mod micro_ray;
mod micro_solve;
mod micro_thermal;
mod micro_tool;
mod world_devices;

pub use bench::{
    BenchReading, BenchSupply, BlackBoxNode, DEFAULT_SOURCE_RESISTANCE_OHM, EnergyLedger,
};
pub use blueprints::{
    BLUEPRINT_CELL_M, Blueprint, THERMAL_RELAY_TRIP_TEMP_K, best_conductor, best_handle,
    brightest_filament, hardest_rock, heater_element, knife_switch, refractory_insulator,
    toughest_rock,
};
pub use circuit_net::{
    CopperWire, MAX_WIRE_SPAN_M, MicroDeviceId, Pin, PinRef, WIRE_CROSS_SECTION_M2, WIRE_SLACK,
    WireError, WireId, WireReading, WireStock,
};
pub use device_save::{
    GridSave, MICRO_SAVE_VERSION, MicroDeviceSave, MicroWorldSave, PersistError, WireSave,
    grid_from_save, grid_to_save,
};
pub use error::{BlueprintError, CompileError, GridError};
pub use micro_compile::{
    CompileStats, CompiledBlackBox, HOT_SPOT_POWER_FRACTION, MAX_THERMAL_NODES, ThermalNode,
    compile_blackbox, compile_or_inert,
};
pub use micro_grid::{
    CellPos, DEFAULT_CELL_M, MAX_PORTS, MICRO_CELLS, MICRO_DIM, MicroGrid, MicroPort, cell_index,
    cell_pos,
};
pub use micro_mesh::{MicroMesh, MicroVertex, bake_micro_mesh};
pub use micro_ray::{MicroRayHit, raycast_micro_grid};
pub use micro_thermal::{
    BlackBoxState, DRAPER_POINT_K, Evaluation, FULL_GLOW_K, NATURAL_CONVECTION_W_M2K,
    REFERENCE_AMBIENT_K, STEFAN_BOLTZMANN_W_M2K4, glow_factor,
};
pub use micro_tool::{CompiledTool, TOOL_CELL_M, ToolArchetype, ToolMaterial, compile_tool};
pub use world_devices::{
    BUS_BUFFER_S, DEFAULT_DEVICE_SCALE_M, DevicePose, DeviceReading, Feed, Generator,
    MAX_DEVICE_STEP_S, MicroDeviceWorld, PlacedMicroDevice, TRIP_HYSTERESIS_K, TapDemand,
    WIRING_RANGE_M, WorldLedger,
};
