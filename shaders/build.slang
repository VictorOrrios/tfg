#include "shaderio.h"               // Shared definitions with CPU
#include "utils/common.slang"       // Shared definitions with shaders
#include "utils/bbox.slang"         // AABB helpers
#include "utils/sdf.slang"          // SDF functions, operations and primitives
#include "utils/descriptors.slang"  // External memory definitions

uint64_t brickBlasAddress() {
  return (uint64_t(pushConst.asp.brickBlasHi) << 32) | uint64_t(pushConst.asp.brickBlasLo);
}

int allocPointer() {
  int index;
  InterlockedAdd(counters[int(Counters::allocCounter)], 1, index);
  index = index % NUM_BRICKS_IN_ATLAS;

  // Out of space in atlas warning
  // if(counters[int(Counters::allocCounter)] -
  // counters[int(Counters::freeCounter)] > NUM_BRICKS_IN_ATLAS)
  //  printf("WARN: ATLAS IS FULL\n");

  return free_list[index];
}

void freePointer(int pointer) {
  // Out of range pointer
  if (pointer >= NUM_BRICKS_IN_ATLAS)
    return;

  int index;
  InterlockedAdd(counters[int(Counters::freeCounter)], 1, index);
  index = index % NUM_BRICKS_IN_ATLAS;
  free_list[index] = pointer;
}

inline float3x4 createTransform(int3 id, int level) {
  const float s = BRICK_SIZES[level];
  float3 pos = id * s;
  return float3x4(s, 0, 0, pos.x, 0, s, 0, pos.y, 0, 0, s, pos.z);
}

void updateInstance(int instIdx, int3 id, int level) {
  instancesBrick[instIdx].mask = 0xFF;
  instancesBrick[instIdx].transform = createTransform(id, level);
  instancesBrick[instIdx].instanceCustomIndex = level;
  instancesBrick[instIdx].blasAddress = brickBlasAddress();
}

// A null BLAS makes the slot inactive, which full builds skip but a refit can't change.
void maskInstance(int instIdx) {
  instancesBrick[instIdx].mask = 0x00;
  if (pushConst.asp.brickSlotsInactive != 0)
    instancesBrick[instIdx].blasAddress = 0;
}

// Brings every dead slot in line with brickSlotsInactive after a mode change.
[shader("compute")]
[numthreads(256, 1, 1)]
void syncSlotsMain(uint3 tId: SV_DispatchThreadID) {
  const int i = int(tId.x);
  if (i < NUM_BRICKS_IN_ATLAS && instancesBrick[i].mask == 0)
    instancesBrick[i].blasAddress = pushConst.asp.brickSlotsInactive != 0 ? 0 : brickBlasAddress();
}

/*
// Potential optimization
[[vk::binding(BindingPoints::cullMask)]] RWStructuredBuffer<uint> cullMask;

[shader("compute")]
[numthreads(256, 1, 1)]
void cullMain(uint3 groupId: SV_GroupID, uint3 groupThreadId: SV_GroupThreadID) {
  const uint jobIdx = groupId.x;              // one row of groups per build job
  const uint ob = groupId.y * 256 + groupThreadId.x; // one thread per object
  const BuildJob job = build_job_queue[jobIdx];

  const int lvl = job.min_id_level.w;
  const float bs = BRICK_SIZES[lvl];
  const float r = MAX_BRICK_VALUES[lvl];
  const float3 cMin = (float3(job.min_id_level.xyz) + 0.5) * bs;
  const float3 cMax = (float3(job.min_id_level.xyz + job.num_b.xyz - 1) + 0.5) * bs;

  bool near = false;
  if (ob < uint(pushConst.numObjects)) {
    const Bbox bb = aabbs[ob];
    near = all(cMax >= bb.bMin - r) && all(cMin <= bb.bMax + r);
  }
  // The 32 threads of a warp hold 32 consecutive objects: their answers
  // form exactly one 32-bit word of the mask.
  const uint4 ballot = WaveActiveBallot(near);
  if (WaveIsFirstLane())
    cullMask[jobIdx * MASK_WORDS + ob / 32] = ballot.x;
}
float buildJobMapGlobalCulled(float3 point, int level, uint jobIdx,
                              out uint32_t nearObjectList[NEAR_OBJECT_LIST_SIZE]) {
  const float iniD = 10000.0f;
  const float nearRange = MAX_BRICK_VALUES[level];
  float result = iniD;
  int nearObejctListIdx = 0;
  const uint numWords = (uint(pushConst.numObjects) + 31) / 32;

  for (uint w = 0; w < numWords; w++) {
    uint bits = cullMask[jobIdx * MASK_WORDS + w];
    while (bits != 0) {
      const uint b = firstbitlow(bits);
      bits &= bits - 1;
      const int obIdx = int(w * 32 + b);

      float3 p = float3(point);
      Bbox bbox = aabbs[obIdx];
      if (!nearBbox(p, bbox, nearRange))
        continue;

      SceneObject params = objects[obIdx];
      result = mapSceneObject(p, params, result);

      if (nearObejctListIdx < NEAR_OBJECT_LIST_SIZE)
        nearObjectList[nearObejctListIdx] = uint32_t(obIdx);
      nearObejctListIdx++;
    }
  }

  if (nearObejctListIdx < NEAR_OBJECT_LIST_SIZE) {
    nearObjectList[nearObejctListIdx] = MAX_SCENE_OBJECTS + 1;
  } else {
    nearObjectList[0] = MAX_SCENE_OBJECTS + 1;
  }

  return result;
}
*/

float buildJobMap(float3 point, int level,
                  out uint32_t nearObjectList[NEAR_OBJECT_LIST_SIZE]) {
  const float iniD = 10000.0f;
  const float nearRange = MAX_BRICK_VALUES[level];
  float result = iniD;
  int nearObejctListIdx = 1;

  for (int obIdx = 0; obIdx < pushConst.numObjects; obIdx++) {
    float3 p = float3(point);
    Bbox bbox = aabbs[obIdx];

    // If not inside bbox primitive continue with next
    if (!nearBbox(p, bbox, nearRange))
      continue;

    // Compute map value
    SceneObject params = objects[obIdx];
    result = mapSceneObject(p, params, result);

    // Add object to near list
    if (nearObejctListIdx < NEAR_OBJECT_LIST_SIZE)
      nearObjectList[nearObejctListIdx] = uint32_t(obIdx);
    nearObejctListIdx++;
  }

  nearObjectList[0] = nearObejctListIdx-1;

  return result;
}

float buildJobMapRayQ(float3 point, int level,
                  out uint32_t nearObjectList[NEAR_OBJECT_LIST_SIZE]) {
  const float iniD = 10000.0f;
  const float nearRange = MAX_BRICK_VALUES[level];
  float result = iniD;

  objASQuery(point, level, nearObjectList);

  if(nearObjectList[0] >= NEAR_OBJECT_LIST_SIZE-1){
    printf("objASQuery failed: %i, %i, %i, %i\n",nearObjectList[0],nearObjectList[1],nearObjectList[2],nearObjectList[3]);
    return map(point, level);
  }

  const int size = nearObjectList[0]+1;
  for (int i = 1; i < size; i++) {
    int obIdx = nearObjectList[i];
    float3 p = float3(point);
    SceneObject params = objects[obIdx];
    result = mapSceneObject(p, params, result);
  }

  return result;
}

[shader("compute")]
[numthreads(MAX_BUILD_JOB_SIZE, MAX_BUILD_JOB_SIZE, MAX_BUILD_JOB_SIZE)]
void computeMain(uint3 tId: SV_DispatchThreadID) {
  const int3 hole_min = int3(NUM_BRICKS_PER_AXIS / 4 + 1);
  const int3 hole_max = int3(NUM_BRICKS_PER_AXIS * 3 / 4);

  const int jobIdx = tId.z / MAX_BUILD_JOB_SIZE;
  const BuildJob job =
      build_job_queue[jobIdx]; // Group shared memory might be faster
  const int3 brickOffset = int3(tId.x, tId.y, tId.z % MAX_BUILD_JOB_SIZE);

  // Out of bounds thread for this build job => Discard
  if (any(brickOffset >= job.num_b.xyz))
    return;

  const int level = job.min_id_level.w;
  const int3 brickId = job.min_id_level.xyz + brickOffset;

  // Transform global id to a relative id to the camera id
  const int3 camId = sceneInfo.cameraId0.xyz >> level;
  const int3 relBrickId = brickId - camId + (NUM_BRICKS_PER_AXIS / 2);

  int3 brickIndex = id2index(brickId);
  int3 clipIndex = brickIdx2clipIdx(brickIndex, level);

  // Atomic OR of dirty bit into clip pointer. To prevent repeted brick jobs
  int prevClipPointer;
  InterlockedOr(clipMap[clipIndex], DIRTY_BIT, prevClipPointer);

  if ((prevClipPointer & DIRTY_BIT) == 0) {
    // Brickjob will be executed and the dirty bit cleaned
    BrickJob brickJob = BrickJob(int4(brickId, level));

    const bool brick_inside_hole =
        level > 0 && all(relBrickId >= hole_min) && all(relBrickId < hole_max);
    const bool brick_allocated = prevClipPointer < NUM_BRICKS_IN_ATLAS;

    // If brick inside hole => Free brick
    if (brick_inside_hole) {
      if (brick_allocated) {
        freePointer(prevClipPointer);
        maskInstance(prevClipPointer);
        clipMap[clipIndex] = UNIFORM_POSITIVE_BRICK_POINTER | DIRTY_BIT;
      }
    } else {
      const float brick_size = BRICK_SIZES[level];
      const float max_brick_value = MAX_BRICK_VALUES[level];
      const float max_brick_instance_value = MAX_BRICK_INSTANCE_VALUES[level];

      // Evaluate scene at brick center
      float3 p = (float3(brickId) + 0.5) * brick_size;

      uint32_t nearObjectList[NEAR_OBJECT_LIST_SIZE];
      float centerSDF;
      if (USE_NEAR_OBJECT_LIST) {
        centerSDF = buildJobMapRayQ(p, level, nearObjectList);
      } else {
        centerSDF = map(p, level);
      }

      bool outside_max = abs(centerSDF) > max_brick_value; // Atlas cull
      int instance_ptr = prevClipPointer; // Pointer to update/mask

      // Uniform value brick check
      if (outside_max) {
        if (brick_allocated) {
          freePointer(prevClipPointer);
          // The brick is gone, so its instance has to leave the TLAS too.
          // Without this the freed brick keeps being intersected and masks
          // whatever is really there.
          maskInstance(prevClipPointer);
        }
        int newPointer = centerSDF < 0 ? UNIFORM_NEGATIVE_BRICK_POINTER
                                       : UNIFORM_POSITIVE_BRICK_POINTER;
        clipMap[clipIndex] = newPointer | DIRTY_BIT;
      } else {
        if (!brick_allocated) {
          int newPointer = allocPointer();
          instance_ptr = newPointer;
          clipMap[clipIndex] = newPointer | DIRTY_BIT;
        }

        if (USE_NEAR_OBJECT_LIST) {
          // Write near object list
          int3 nolIdx = pointer2nearObejctListIdx(instance_ptr);
          const int size = nearObjectList[0]+1;
          for (int i = 0; i < size; i++) {
            int3 idx = int3(nolIdx.x, nolIdx.y, i);
            nearObjectListAtlas[idx] = nearObjectList[i];
          }
        }

        if (abs(centerSDF) <= max_brick_instance_value) { // RTX Instance cull
          updateInstance(instance_ptr, brickId, level);
        } else if (brick_allocated) {
          maskInstance(instance_ptr);
        }
      }
    }

    // An empty brick has nothing to fill, so only clean its dirty bit
    const int clipPointer = clipMap[clipIndex] & NOT_DIRTY_BIT;
    if (clipPointer >= NUM_BRICKS_IN_ATLAS) {
      clipMap[clipIndex] = clipPointer;
      return;
    }

    // Add to brick job queue with the nextBrickJob counter
    uint brickJobIndex;
    InterlockedAdd(counters[int(Counters::nextBrickJob)], 1, brickJobIndex);
    brick_job_queue[brickJobIndex] = brickJob;

    // Out of space in brick job queue warning
    // if(brickJobIndex >= MAX_NUM_BRICK_JOBS)
    //  printf("Out off space for brick job\n");

    // Add +1 to brick job groups.y if necesary
    if (brickJobIndex % BRICK_JOB_GROUP_X_DISPATCH_SIZE == 0) {
      InterlockedAdd(indirect_commands[0].y, 1);
    }
  }
}
