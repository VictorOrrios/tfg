#pragma once

#ifndef SHADERIO_H
#define SHADERIO_H

#ifdef __cplusplus
#define CHECK_STRUCT_ALIGNMENT(_s) static_assert(sizeof(_s) % 8 == 0);
#define CHECK_GRID_ALIGNMENT(_s) static_assert((_s) % 8 == 0);
#define CHECK_ARRAY_SIZE(_a) static_assert(int(sizeof(_a) / sizeof((_a)[0])) == CLIPMAP_LEVELS)
#define CHECK_24_BIT_LIMIT(_s) static_assert((_s) < (1<<24));
#elif defined(__SLANG__)
#define CHECK_STRUCT_ALIGNMENT(_s)
#define CHECK_GRID_ALIGNMENT(_s)
#define CHECK_ARRAY_SIZE(_a)
#define CHECK_24_BIT_LIMIT(_s)
#endif

#include "nvshaders/slang_types.h"

NAMESPACE_SHADERIO_BEGIN()

// Test scene
#define TEST_NONE 0
#define TEST_CHESS 1
#define TEST_BOX 2
#define TEST_PHYSICS 3
#define TEST_ORBITAL_SCENES 4
#define TEST_ULTRA_EXTENSE 5

#define CURRENT_TEST TEST_NONE

// Ablation settings
#define ABLATION_NONE 0                 // Optimal behaviour
#define ABLATION_NOL 1                  // Turns off near object list
#define ABLATION_MATERIALS 2            // Turns off material using the NOL
#define ABLATION_COMPUTE_TRACING 3      // Switches from hardware tracing to compute tracing
#define ABLATION_LOD 4                  // Only 1 clipmap level
#define ABLATION_INCREMENTAL_UPDATES 5  // Turns every update into a complete dense update
#define ABLATION_SPHERE_TRACING 6       // Tracing is done via sphere tracing
#define ABLATION_SMOOTH_NORMALS 7       // Turns off smooth normals

#define CURRENT_ABLATION ABLATION_NONE

// Dispatch group counts
#define WORKGROUP_SIZE_1D 64
#define WORKGROUP_SIZE_2D 16
#define WORKGROUP_SIZE_3D 8

// Buffers static max limit
#define MAX_SCENE_OBJECTS 2048*8*4
CHECK_24_BIT_LIMIT(MAX_SCENE_OBJECTS)
#define MAX_SCENE_DYNAMIC_OBJECTS 512*4
#define MAX_MATERIALS 32
#define BRICK_PER_ATLAS_AXIS 512
const static int NUM_BRICKS_IN_ATLAS = BRICK_PER_ATLAS_AXIS*BRICK_PER_ATLAS_AXIS;

// Global grid parameters

// NUM_BRICKS_PER_AXIS: How many bricks per axis per level in clip map
// BRICK_SIZE: How many values per axis does a brick store
// CLIPMAP_LEVELS: How many levels are in the clip map | WARNING: If updated then all sizes MUST BE UPDATED TO
// L0_AXIS_WORLD_SIZE: Axis size of the first clip map level
#if CURRENT_ABLATION == ABLATION_LOD
  #if CURRENT_TEST == TEST_BOX
    #define NUM_BRICKS_PER_AXIS 200
    #define BRICK_SIZE          8
    #define CLIPMAP_LEVELS      1
    #define L0_AXIS_WORLD_SIZE  (30.0+10.0)*2.0
  #elif CURRENT_TEST == TEST_ULTRA_EXTENSE
    #define NUM_BRICKS_PER_AXIS 200
    #define BRICK_SIZE          8
    #define CLIPMAP_LEVELS      1
    #define L0_AXIS_WORLD_SIZE  200.0
  #else
    #define NUM_BRICKS_PER_AXIS 200
    #define BRICK_SIZE          8
    #define CLIPMAP_LEVELS      1
    #define L0_AXIS_WORLD_SIZE  (22.0+50.0)*2.0
  #endif
#else
  #define NUM_BRICKS_PER_AXIS 64
  #define BRICK_SIZE          8
  #define CLIPMAP_LEVELS      8
  #define L0_AXIS_WORLD_SIZE  2.0
#endif
CHECK_GRID_ALIGNMENT(NUM_BRICKS_PER_AXIS) // Power of two needed for faster calculations

// Material atlas
#define MAT_PER_BRICK_AXIS  0   // How many materials are stored per brick axis. Needs to be >= 2 to work, if not it deactivates

// Near objects list atlas
// How big is the near object list that the brick jobs use. Needs to be >= 1 to work, if not it deactivates
#if CURRENT_ABLATION == ABLATION_NOL
  #define NEAR_OBJECT_LIST_SIZE 0
#elif CURRENT_TEST == TEST_CHESS
    #define NEAR_OBJECT_LIST_SIZE (512*2)
#elif CURRENT_TEST == TEST_BOX
    #define NEAR_OBJECT_LIST_SIZE (512*8)
#else
    // Long enough that the Reef and City lists rarely fill up
    #define NEAR_OBJECT_LIST_SIZE (512*4)
#endif

#if NEAR_OBJECT_LIST_SIZE >1
  #define USE_NEAR_OBJECT_LIST true
#else
  #define USE_NEAR_OBJECT_LIST false
#endif

// Extent calculations
const static int NUM_VOXELS_PER_AXIS = NUM_BRICKS_PER_AXIS*(BRICK_SIZE-1);
const static int NUM_VALUES_PER_AXIS = NUM_BRICKS_PER_AXIS*BRICK_SIZE;


// Sizes definition
#define S_AXIS(level) (L0_AXIS_WORLD_SIZE * (1<<level))
#define S_BRICK(level) (S_AXIS(level) / NUM_BRICKS_PER_AXIS)
#define S_VOXEL(level) (S_BRICK(level) / (BRICK_SIZE - 1))
#define MAX_VOXEL_V(level) (float(2.5 * sqrt(3.0 * S_VOXEL(level) * S_VOXEL(level))))
#define BRICK_R(level) (float(sqrt(3.0)/2.0 * S_BRICK(level)))
#define MAX_BRICK_V(level) (BRICK_R(level) + MAX_VOXEL_V(level))
#define MAX_BRICK_I_V(level) (BRICK_R(level) + float(S_VOXEL(level))/10.0f)

#if CURRENT_ABLATION == ABLATION_LOD
  const static float AXIS_SIZES[CLIPMAP_LEVELS] = {
    S_AXIS(0)};
  const static float BRICK_SIZES[CLIPMAP_LEVELS] = {
    S_BRICK(0)};
  const static float VOXEL_SIZES[CLIPMAP_LEVELS] = {
    S_VOXEL(0)};
  const static float MAX_VOXEL_VALUES[CLIPMAP_LEVELS] = {
    MAX_VOXEL_V(0)};
  const static float MAX_BRICK_VALUES[CLIPMAP_LEVELS] = {
    MAX_BRICK_V(0)};
  const static float MAX_BRICK_INSTANCE_VALUES[CLIPMAP_LEVELS] = {
    MAX_BRICK_I_V(0)};
#else
  const static float AXIS_SIZES[CLIPMAP_LEVELS] = {
    S_AXIS(0),S_AXIS(1),S_AXIS(2),S_AXIS(3),S_AXIS(4),S_AXIS(5),S_AXIS(6),S_AXIS(7)};
  const static float BRICK_SIZES[CLIPMAP_LEVELS] = {
    S_BRICK(0),S_BRICK(1),S_BRICK(2),S_BRICK(3),S_BRICK(4),S_BRICK(5),S_BRICK(6),S_BRICK(7)};
  const static float VOXEL_SIZES[CLIPMAP_LEVELS] = {
    S_VOXEL(0),S_VOXEL(1),S_VOXEL(2),S_VOXEL(3),S_VOXEL(4),S_VOXEL(5),S_VOXEL(6),S_VOXEL(7)};
  const static float MAX_VOXEL_VALUES[CLIPMAP_LEVELS] = {
    MAX_VOXEL_V(0),MAX_VOXEL_V(1),MAX_VOXEL_V(2),MAX_VOXEL_V(3),MAX_VOXEL_V(4),MAX_VOXEL_V(5),MAX_VOXEL_V(6),MAX_VOXEL_V(7)};
  const static float MAX_BRICK_VALUES[CLIPMAP_LEVELS] = {
    MAX_BRICK_V(0),MAX_BRICK_V(1),MAX_BRICK_V(2),MAX_BRICK_V(3),MAX_BRICK_V(4),MAX_BRICK_V(5),MAX_BRICK_V(6),MAX_BRICK_V(7)};
  const static float MAX_BRICK_INSTANCE_VALUES[CLIPMAP_LEVELS] = {
    MAX_BRICK_I_V(0),MAX_BRICK_I_V(1),MAX_BRICK_I_V(2),MAX_BRICK_I_V(3),MAX_BRICK_I_V(4),MAX_BRICK_I_V(5),MAX_BRICK_I_V(6),MAX_BRICK_I_V(7)};
#endif

/*
const static float AXIS_SIZES[CLIPMAP_LEVELS] = {
  S_AXIS(0),S_AXIS(1),S_AXIS(2),S_AXIS(3),S_AXIS(4),S_AXIS(5),S_AXIS(6),S_AXIS(7),S_AXIS(8),S_AXIS(9)};
const static float BRICK_SIZES[CLIPMAP_LEVELS] = {
  S_BRICK(0),S_BRICK(1),S_BRICK(2),S_BRICK(3),S_BRICK(4),S_BRICK(5),S_BRICK(6),S_BRICK(7),S_BRICK(8),S_BRICK(9)};
const static float VOXEL_SIZES[CLIPMAP_LEVELS] = {
  S_VOXEL(0),S_VOXEL(1),S_VOXEL(2),S_VOXEL(3),S_VOXEL(4),S_VOXEL(5),S_VOXEL(6),S_VOXEL(7),S_VOXEL(8),S_VOXEL(9)};
const static float MAX_VOXEL_VALUES[CLIPMAP_LEVELS] = {
  MAX_VOXEL_V(0),MAX_VOXEL_V(1),MAX_VOXEL_V(2),MAX_VOXEL_V(3),MAX_VOXEL_V(4),MAX_VOXEL_V(5),MAX_VOXEL_V(6),MAX_VOXEL_V(7),MAX_VOXEL_V(8),MAX_VOXEL_V(9)};
const static float MAX_BRICK_VALUES[CLIPMAP_LEVELS] = {
  MAX_BRICK_V(0),MAX_BRICK_V(1),MAX_BRICK_V(2),MAX_BRICK_V(3),MAX_BRICK_V(4),MAX_BRICK_V(5),MAX_BRICK_V(6),MAX_BRICK_V(7),MAX_BRICK_V(8),MAX_BRICK_V(9)};
 */
/*
 const static float AXIS_SIZES[CLIPMAP_LEVELS] = {
  S_AXIS(0),S_AXIS(1)};
const static float BRICK_SIZES[CLIPMAP_LEVELS] = {
  S_BRICK(0),S_BRICK(1)};
const static float VOXEL_SIZES[CLIPMAP_LEVELS] = {
  S_VOXEL(0),S_VOXEL(1)};
const static float MAX_VOXEL_VALUES[CLIPMAP_LEVELS] = {
  MAX_VOXEL_V(0),MAX_VOXEL_V(1)};
const static float MAX_BRICK_VALUES[CLIPMAP_LEVELS] = {
  MAX_BRICK_V(0),MAX_BRICK_V(1)};
const static float MAX_BRICK_INSTANCE_VALUES[CLIPMAP_LEVELS] = {
  MAX_BRICK_I_V(0),MAX_BRICK_I_V(1)};
  */

/*
const static float AXIS_SIZES[CLIPMAP_LEVELS] = {
    S_AXIS(0),  S_AXIS(1),  S_AXIS(2),  S_AXIS(3),  S_AXIS(4),
    S_AXIS(5),  S_AXIS(6),  S_AXIS(7),  S_AXIS(8),  S_AXIS(9),
    S_AXIS(10), S_AXIS(11), S_AXIS(12), S_AXIS(13), S_AXIS(14),
    S_AXIS(15), S_AXIS(16), S_AXIS(17), S_AXIS(18), S_AXIS(19),
    S_AXIS(20), S_AXIS(21), S_AXIS(22), S_AXIS(23), S_AXIS(24),
    S_AXIS(25), S_AXIS(26), S_AXIS(27), S_AXIS(28), S_AXIS(29)
};

const static float BRICK_SIZES[CLIPMAP_LEVELS] = {
    S_BRICK(0),  S_BRICK(1),  S_BRICK(2),  S_BRICK(3),  S_BRICK(4),
    S_BRICK(5),  S_BRICK(6),  S_BRICK(7),  S_BRICK(8),  S_BRICK(9),
    S_BRICK(10), S_BRICK(11), S_BRICK(12), S_BRICK(13), S_BRICK(14),
    S_BRICK(15), S_BRICK(16), S_BRICK(17), S_BRICK(18), S_BRICK(19),
    S_BRICK(20), S_BRICK(21), S_BRICK(22), S_BRICK(23), S_BRICK(24),
    S_BRICK(25), S_BRICK(26), S_BRICK(27), S_BRICK(28), S_BRICK(29)
};

const static float VOXEL_SIZES[CLIPMAP_LEVELS] = {
    S_VOXEL(0),  S_VOXEL(1),  S_VOXEL(2),  S_VOXEL(3),  S_VOXEL(4),
    S_VOXEL(5),  S_VOXEL(6),  S_VOXEL(7),  S_VOXEL(8),  S_VOXEL(9),
    S_VOXEL(10), S_VOXEL(11), S_VOXEL(12), S_VOXEL(13), S_VOXEL(14),
    S_VOXEL(15), S_VOXEL(16), S_VOXEL(17), S_VOXEL(18), S_VOXEL(19),
    S_VOXEL(20), S_VOXEL(21), S_VOXEL(22), S_VOXEL(23), S_VOXEL(24),
    S_VOXEL(25), S_VOXEL(26), S_VOXEL(27), S_VOXEL(28), S_VOXEL(29)
};

const static float MAX_VOXEL_VALUES[CLIPMAP_LEVELS] = {
    MAX_VOXEL_V(0),  MAX_VOXEL_V(1),  MAX_VOXEL_V(2),  MAX_VOXEL_V(3),  MAX_VOXEL_V(4),
    MAX_VOXEL_V(5),  MAX_VOXEL_V(6),  MAX_VOXEL_V(7),  MAX_VOXEL_V(8),  MAX_VOXEL_V(9),
    MAX_VOXEL_V(10), MAX_VOXEL_V(11), MAX_VOXEL_V(12), MAX_VOXEL_V(13), MAX_VOXEL_V(14),
    MAX_VOXEL_V(15), MAX_VOXEL_V(16), MAX_VOXEL_V(17), MAX_VOXEL_V(18), MAX_VOXEL_V(19),
    MAX_VOXEL_V(20), MAX_VOXEL_V(21), MAX_VOXEL_V(22), MAX_VOXEL_V(23), MAX_VOXEL_V(24),
    MAX_VOXEL_V(25), MAX_VOXEL_V(26), MAX_VOXEL_V(27), MAX_VOXEL_V(28), MAX_VOXEL_V(29)
};

const static float MAX_BRICK_VALUES[CLIPMAP_LEVELS] = {
    MAX_BRICK_V(0),  MAX_BRICK_V(1),  MAX_BRICK_V(2),  MAX_BRICK_V(3),  MAX_BRICK_V(4),
    MAX_BRICK_V(5),  MAX_BRICK_V(6),  MAX_BRICK_V(7),  MAX_BRICK_V(8),  MAX_BRICK_V(9),
    MAX_BRICK_V(10), MAX_BRICK_V(11), MAX_BRICK_V(12), MAX_BRICK_V(13), MAX_BRICK_V(14),
    MAX_BRICK_V(15), MAX_BRICK_V(16), MAX_BRICK_V(17), MAX_BRICK_V(18), MAX_BRICK_V(19),
    MAX_BRICK_V(20), MAX_BRICK_V(21), MAX_BRICK_V(22), MAX_BRICK_V(23), MAX_BRICK_V(24),
    MAX_BRICK_V(25), MAX_BRICK_V(26), MAX_BRICK_V(27), MAX_BRICK_V(28), MAX_BRICK_V(29)
};
 */

// Build & Brick jobs constants
#define MAX_BUILD_JOB_SIZE 8
#define BRICK_JOB_GROUP_X_DISPATCH_SIZE 256
const static uint MAX_NUM_BUILD_JOBS = 512*512;
const static uint MAX_NUM_BRICK_JOBS = MAX_NUM_BUILD_JOBS*MAX_BUILD_JOB_SIZE*MAX_BUILD_JOB_SIZE;

// Dirty bit definitions for mutual exclusion
#define DIRTY_BIT 0x80000000        // Most significant bit of a 32 bit variable
#define NOT_DIRTY_BIT (~DIRTY_BIT)

// Magic pointer indicating unirform values in brick (not stored in atlas)
const static uint UNIFORM_POSITIVE_BRICK_POINTER = NUM_BRICKS_IN_ATLAS+1;
const static uint UNIFORM_NEGATIVE_BRICK_POINTER = UNIFORM_POSITIVE_BRICK_POINTER+1;

// Rng buffers and images sizes
#define NOISE_TEX_SIZE 1024
#define MAX_NUM_AO_KERNELS 256
#define MAX_NUM_SHADOW_KERNELS 24

// User constants
#define MAX_SHININESS 100

// Shared between Host and Device
enum BindingPoints{
  sceneInfo = 0,
  renderTarget,
  normalBuffer,
  albedoBuffer,
  depthBuffer,
  shadowBuffer,
  shadowSampler,
  shadowScratchBuffer,
  shadowScratchSampler,
  positionBuffer,
  aoBuffer,
  aoScratchBuffer,
  aoSample,
  aoScratchSample,
  gSampler,
  aabbs,
  objects,
  materials,
  dynamicObjects,
  tLasBrick,
  instancesBrick,
  tLasObj,
  instancesObj = tLasObj + CLIPMAP_LEVELS + 1,
  clipMap = instancesObj + CLIPMAP_LEVELS + 1,
  brickAtlas,
  matAtlas,
  nearObjectList,
  buildJobQ,
  brickJobQ,
  counters,
  indirectCommands,
  freeList,
  noise,
  aoKernels,
  shadowKernels,
};

enum Counters{
  nextBrickJob = 0,
  freeCounter = 1,
  allocCounter = 2
};

enum DebugModes{
  dmNone = 0,
  dmDebug,
  dmAlbedo,
  dmNormal,
  dmDepth,
  dmShadow,
  dmPosition,
  dmAO,
  dmBoundingBox
};

enum TracingModes{
  compute=0, rtx, sphere
};

enum class PrimType { Empty=0, Box, Sphere, Torus, Snowman, Plane, Cylinder, Cone };
enum class MaterialType { Normal=0, Debug, Terrain };

struct LightinParams{
  float3 lightDir         = normalize(float3(0.9f,0.2f,0.2f));
  float3 lightDirView     = normalize(float3(0.9f,0.2f,0.2f));
  float3 lightColor       = float3(1.0,0.9,0.7);
  float  lightPower       = 4.8f;
  float3 bowDir           = normalize(float3(0.259f,0.797f,0.556f));
  float3 bowDirView       = normalize(float3(0.67f,0.55f,-0.5f));
  float  bowFar           = 0.785;
  float  bowNear          = 0.809;
  float  bowFade          = 0.95;
  float3 ambientTop       = float3(0.3f, 0.35f, 0.5f);
  float3 ambientBottom    = float3(0.1f, 0.1f, 0.1f);
  float3 fogColor         = float3(0.5f, 0.6f, 0.7f);
  float  fogDensity       = 0.022F;
  float  aoRadius         = 0.5f;
  float  aoBias           = 0.001f;
  int    aoSamples        = 80;
  int    aoTexelSize      = 1;
  int    shadowSamples    = 0;
  int    shadowTexelSize  = 1;
  float  shadowSharpness  = 50.0f;
#if CURRENT_ABLATION == ABLATION_COMPUTE_TRACING
  int    tracingMode      = 0;
#elif CURRENT_ABLATION == ABLATION_SPHERE_TRACING
  int    tracingMode      = 2;
#else
  int    tracingMode      = 1;
#endif
  // analyticSmoothNormal (Smooth normals WIP) returns a near constant normal on
  // NVIDIA, which flattens all shading. Off by default until that is fixed.
#if CURRENT_ABLATION == ABLATION_SMOOTH_NORMALS
  int    smoothNormals    = 0;
#else
  int    smoothNormals    = 1;
#endif
};

struct DebugParams{
  int mode; // Refers to shaderio::DebugModes
  int palette;
  bool brickPercent;
};

struct PhysicsParams{
  float dts;
  float time_dilation = 0.0;
  int sub_steps = 10;
  float3 gravity = float3(0.0f,-9.8f,0.0f);
};

struct ASParams{
  uint brickBlasLo = 0; // BLAS address
  uint brickBlasHi = 0;
  int  brickSlotsInactive = 0; // dead brick slots hold a null BLAS
};

struct PushConstant{
  float time;
  DebugParams debug;
  LightinParams lp;
  PhysicsParams pyp;
  ASParams asp;
  int numObjects;
  int numDynamicObjects;
  uint frameCount = 0;
};

struct SceneInfo{
  float4x4  viewMatrixInv;
  float4x4  projMatrixInv;
  float4x4  viewMatrix;
  float4x4  projMatrix;
  float4    cameraPosition;
  int4      cameraId0;
  float4    cameraId0Pos;
};
CHECK_STRUCT_ALIGNMENT(SceneInfo)

struct SceneObject{
  float4x4 tInv;
  float4 spacing;
  float4 defP;
  float4 terrain;
  float4 primMod;
  int4 limit_octaves;
  float4 bevel;
  float2 round;
  int type;
  int combOp;
  int repOp;
  int defOp;
  int morphPrim;
  float scale;
  float roundness;
  float smoothness;
  float morph;
  uint mat;
  bool physicsActive;
  uint physicsIndex;
  uint _pad1;
  uint _pad2;
};
CHECK_STRUCT_ALIGNMENT(SceneObject)

struct Material{
  float4 albedo_shininess;
  float2 alpha_metalness;
  int type;
  uint _pad;
};
CHECK_STRUCT_ALIGNMENT(Material)

struct BuildJob{
  int4 min_id_level;
  int4 num_b;
};
CHECK_STRUCT_ALIGNMENT(BuildJob)

struct BrickJob{
  int4 id_level;
};
CHECK_STRUCT_ALIGNMENT(BrickJob)

struct DynamicObject{
  float4x4 tInv;
  float4 position;
  float4 rotation;
  float4 prev_position;
  float4 inv_rotation;
  float4 prev_rotation;
  float4 vel;
  float4 omega;
  float4 inv_inertia;
  float4 pos_diff;
  float4 pos_delta;
  float4 omega_delta;
  int type;
  float scale;
  float inv_mass;
  int id;
};
CHECK_STRUCT_ALIGNMENT(DynamicObject)

struct DispatchIndirectCommand {
  uint x;
  uint y;
  uint z;
  uint _pad;
};
CHECK_STRUCT_ALIGNMENT(DispatchIndirectCommand)

struct InstanceData{
  float3x4 transform; // Row-major
  uint instanceCustomIndex : 24;
  uint mask                : 8;
  uint instanceSBTOffset   : 24;
  uint flags               : 8;
  uint64_t blasAddress;
};
CHECK_STRUCT_ALIGNMENT(InstanceData)


NAMESPACE_SHADERIO_END()

#endif
