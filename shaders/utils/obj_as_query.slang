#include "../shaderio.h"     // Shared definitions with CPU
#include "common.slang"      // Shared definitions with shaders
#include "descriptors.slang" // External memory definitions

#define INSERTION_SORT_THRESHOLD 32

#if MAX_SCENE_OBJECTS > (1<<24)
#error "radixSort assumes object indices fit in 16 bits"
#endif

void insertionSort(inout uint list[], uint count) {
  for (uint i = 2; i <= count; ++i) {
    uint key = list[i];
    int j = int(i) - 1;

    while (j >= 1 && list[j] > key) {
      list[j + 1] = list[j];
      --j;
    }

    list[j + 1] = key;
  }
}

void radixSort(inout uint list[]) {
  uint count = list[0];

  if (count <= 1)
    return;

  uint temp[NEAR_OBJECT_LIST_SIZE]; // scratch
  uint histogram[256];

  // 3 pases: 8, 16, 24 bits
  for (uint shift = 0; shift < 24; shift += 8) {
    // Init histogram to 0
    for (uint i = 0; i < 256; ++i)
      histogram[i] = 0;

    // Fill with frecuency
    for (uint i = 1; i <= count; ++i) {
      uint digit = (list[i] >> shift) & 0xFF;
      histogram[digit]++;
    }

    // Turn to acummulative sum
    uint sum = 0;
    for (uint i = 0; i < 256; ++i) {
      uint frequency = histogram[i];
      histogram[i] = sum;
      sum += frequency;
    }

    // Fill scratch using acumm f
    for (uint i = 1; i <= count; ++i) {
      uint value = list[i];
      uint digit = (value >> shift) & 0xFF;

      temp[histogram[digit] + 1] = value;
      histogram[digit]++;
    }

    // Copy to output
    for (uint i = 1; i <= count; ++i)
      list[i] = temp[i];
  }
}

// Fills list in place (count in list[0]): returning long lists by value crashes on NVIDIA.
// Keep a single exit, an early return makes the compiler copy the array again.
void objASQuery(float3 point, int level, out uint32_t list[NEAR_OBJECT_LIST_SIZE]) {
  const float nearRange = MAX_BRICK_VALUES[level];

  RayQuery<RAY_FLAG_NONE> query;

  RayDesc ray;
  ray.Origin = point;
  ray.Direction = float3(0, 0, 1);
  ray.TMin = 0.0;
  ray.TMax = 0.0000001;

  query.TraceRayInline(tlasObj[level], RAY_FLAG_NONE, 0xFF, ray);

  int i = 1;
  while (query.Proceed() && i < NEAR_OBJECT_LIST_SIZE) {
    uint32_t objIdx = (uint32_t)query.CandidateInstanceIndex();
    // if (!nearBbox(point, aabbs[objIdx], nearRange)) continue;
    list[i] = objIdx;
    i++;
  }

  list[0] = i - 1;

  if(i < NEAR_OBJECT_LIST_SIZE-1){
    if ((i-1) > INSERTION_SORT_THRESHOLD) {
      radixSort(list);
    } else {
      insertionSort(list, i-1);
    }
  }else{
    printf("NOL FULL\n");
  }
}
