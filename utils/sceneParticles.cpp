
#include "glm/exponential.hpp"
#include "glm/ext/scalar_constants.hpp"
#include "glm/ext/vector_float3.hpp"
#include "glm/trigonometric.hpp"
#include "nvgui/camera.hpp"
#include "nvutils/logger.hpp"
#include "scene.hpp"
#include "rng.hpp"
#include <cmath>
#include <glm/glm.hpp>
#include <glm/gtc/quaternion.hpp>
#include <numbers>
#include <omp.h>
#include <string>
#include <iostream>
#include <fstream>
#include <vector>
using namespace std;

static float frac(float x) { return x - floorf(x); }

static glm::vec3 particle_freqs(int i, float speed) {
  return speed * glm::vec3(0.5f + frac(i * 0.6180339887f),
                           0.5f + frac(i * 0.7548776662f),
                           0.5f + frac(i * 0.5698402910f));
}

static glm::vec3 particle_phases(int i) {
  return 2.0f * std::numbers::pi_v<float> *
         glm::vec3(frac(i * 0.3819660113f), frac(i * 0.2451223338f),
                   frac(i * 0.4301597090f));
}

static glm::vec3 particle_axis(int i) {
  glm::vec3 a(frac(i * 0.6180339887f) - 0.5f, frac(i * 0.5698402910f) - 0.5f,
              frac(i * 0.2451223338f) - 0.5f);

  float len = glm::length(a);

  if (len < 1e-4f)
    return glm::vec3(0.f, 1.f, 0.f);

  return a / len;
}

glm::quat particleRotation(int index, float time, float speed) {
  glm::vec3 axis = particle_axis(index);
  glm::vec3 phi = particle_phases(index);

  float angle = 0.7f * speed * time + phi.x;

  return glm::angleAxis(angle, axis);
}

glm::vec3 particlePosition(int index, float time, float speed,
                           const glm::vec3 &domainMin,
                           const glm::vec3 &domainMax) {
  glm::vec3 w = particle_freqs(index, speed);
  glm::vec3 phi = particle_phases(index);

  glm::vec3 u(cosf(w.x * time + phi.x), cosf(w.y * time + phi.y),
              cosf(w.z * time + phi.z));

  glm::vec3 extent = domainMax - domainMin;

  return domainMin + (u * 0.5f + 0.5f) * extent;
}

void Scene::doTest(float time){
  switch (CURRENT_TEST) {
    default:
    case TEST_NONE:{
      // Nothing
      break;
    }
    case TEST_CHESS:{
      dynamicTestUpdateChess(time);
      break;
    }
    case TEST_BOX:{
      dynamicTestUpdateBox(time);
      break;
    }
    case TEST_PHYSICS:{
      dynamicTestUpdatePhysics(time);
      break;
    }
    case TEST_ORBITAL_SCENES:{
      dynamicTestUpdateOrbital(time);
      break;
    }
    case TEST_ULTRA_EXTENSE:{
      dynamicTestUpdateUltraExtense(time);
      break;
    }
  }
}

void Scene::dynamicTestUpdateChess(float time) {
  static float timeLast = 0;
  float delta = time - timeLast;
  timeLast = time;

  std::string name =
      "test_chess_abalation_" + std::to_string(CURRENT_ABLATION) + ".txt";
  static ofstream output(name);

  static int phase = -1;
  static int maxPhase = 4;

  static const int sampleSizes[] = {
      16,  24,   32,   48,   64,   96,   128,  192,  256,   384,   512,
      768, 1024, 1536, 2048, 3072, 4096, 6144, 8192, 16384, 32768, 65536};

  static const int numSizes = sizeof(sampleSizes) / sizeof(sampleSizes[0]);

  static int currIndex = numSizes - 1;
  static int maxSamples = 140;
  static int currSamples = maxSamples + 1;

  const std::string phases[] = {"boxes", "cylinders", "mixed", "spheres",
                                "spheres_blobby"};

  // Skip phase if time threshold exceeded
  if (currSamples > 5 && delta > 200.0 / 1000) {
    currSamples = 0;
    phase += 1;
    currIndex = 0;

    setSceneObjects(phase, sampleSizes[currIndex]);

    LOGI("SKIPPING PHASE, TIME THRESHOLD EXCEEDED\n");
    return;
  }

  // If ended
  if (phase > maxPhase)
    return;
  if (time < 1.0)
    return;

  if (currSamples >= maxSamples) {
    // Record test
    if (phase >= 0) {
      recordSnapshot(output, phases[phase], sampleSizes[currIndex]);
    }

    // Advance sample size
    currIndex++;
    currSamples = 0;

    // Advance phase
    if (currIndex >= numSizes) {
      phase++;
      currIndex = 0;

      if (phase > maxPhase) {
        LOGI("TEST DONE");
        output.close();
        return;
      }
    }

    // Update scene
    setSceneObjects(phase, sampleSizes[currIndex]);

  } else {
    // Record sample
    currSamples++;
  }

  animateParticlesChess(time + 10.0, sampleSizes[currIndex]);
}

void Scene::dynamicTestUpdateBox(float time) {
  static float timeLast = 0;
  float delta = time - timeLast;
  timeLast = time;

  std::string name =
      "test_bbox_abalation_" + std::to_string(CURRENT_ABLATION) + ".txt";
  static ofstream output(name);

  static int phase = -1;
  static int maxPhase = 4;

  static const int sampleSizes[] = {
      16,  24,   32,   48,   64,   96,   128,  192,  256,   384,   512,
      768, 1024, 1536, 2048, 3072, 4096, 6144, 8192, 16384, 32768, 65536};

  static const int numSizes = sizeof(sampleSizes) / sizeof(sampleSizes[0]);

  static int currIndex = numSizes - 1;
  static int maxSamples = 140;
  static int currSamples = maxSamples + 1;

  const std::string phases[] = {"boxes", "cylinders", "mixed", "spheres",
                                "spheres_blobby"};

  // Skip phase if time threshold exceeded
  if (currSamples > 5 && delta > 200.0 / 1000) {
    currSamples = 0;
    phase += 1;
    currIndex = 0;

    setSceneObjects(phase, sampleSizes[currIndex]);

    LOGI("SKIPPING PHASE, TIME THRESHOLD EXCEEDED\n");
    return;
  }

  // If ended
  if (phase > maxPhase)
    return;
  if (time < 1.0)
    return;

  if (currSamples >= maxSamples) {
    // Record test
    if (phase >= 0) {
      recordSnapshot(output, phases[phase], sampleSizes[currIndex]);
    }

    // Advance sample size
    currIndex++;
    currSamples = 0;

    // Advance phase
    if (currIndex >= numSizes) {
      phase++;
      currIndex = 0;

      if (phase > maxPhase) {
        LOGI("TEST DONE");
        output.close();
        return;
      }
    }

    // Update scene
    setSceneObjects(phase, sampleSizes[currIndex]);

  } else {
    // Record sample
    currSamples++;
  }

  animateParticlesBox(time + 10.0,glm::vec3(-10.0f),glm::vec3(10.0f));
}

void Scene::dynamicTestUpdateUltraExtense(float time) {
  static float timeLast = 0;
  float delta = time - timeLast;
  timeLast = time;

  std::string name =
      "test_ultra_extense_abalation_" + std::to_string(CURRENT_ABLATION) + ".txt";
  static ofstream output(name);

  static int phase = -1;
  static int maxPhase = 4;

  static const int sampleSizes[] = {
      16,  24,   32,   48,   64,   96,   128,  192,  256,   384,   512,
      768, 1024, 1536, 2048, 3072, 4096, 6144, 8192, 16384, 32768, 65536};

  static const int numSizes = sizeof(sampleSizes) / sizeof(sampleSizes[0]);

  static int currIndex = numSizes - 1;
  static int maxSamples = 140;
  static int currSamples = maxSamples + 1;

  const std::string phases[] = {"boxes", "cylinders", "mixed", "spheres",
                                "spheres_blobby"};

  // Skip phase if time threshold exceeded
  if (currSamples > 5 && delta > 200.0 / 1000) {
    currSamples = 0;
    phase += 1;
    currIndex = 0;

    setSceneObjects(phase, sampleSizes[currIndex]);

    LOGI("SKIPPING PHASE, TIME THRESHOLD EXCEEDED\n");
    return;
  }

  // If ended
  if (phase > maxPhase)
    return;
  if (time < 1.0)
    return;

  if (currSamples >= maxSamples) {
    // Record test
    if (phase >= 0) {
      recordSnapshot(output, phases[phase], sampleSizes[currIndex]);
    }

    // Advance sample size
    currIndex++;
    currSamples = 0;

    // Advance phase
    if (currIndex >= numSizes) {
      phase++;
      currIndex = 0;

      if (phase > maxPhase) {
        LOGI("TEST DONE");
        output.close();
        return;
      }
    }

    // Update scene
    setSceneObjects(phase, sampleSizes[currIndex]);

  } else {
    // Record sample
    currSamples++;
  }

  animateParticlesBox(time + 10.0,glm::vec3(-100.0f),glm::vec3(100.0f));
}

void Scene::dynamicTestUpdatePhysics(float time)
{
    static bool setupDone = false;

    if (setupDone)
        return;

    Node* plain = createNode(shaderio::PrimType::Plane);
    plain->gp.position = glm::vec3(0.0f);
    updateNodeData(plain);
    addNode(plain);

    Node* sphere = createNode(shaderio::PrimType::Sphere);
    sphere->gp.scale = 3.5f;
    sphere->sdp.combOp =
        static_cast<int>(CombinationOp::Substraction) + 2;
    sphere->sdp.smoothness = 0.04f;

    updateNodeData(sphere);
    addNode(sphere);

    const int numOfParticles = 512*4;

    std::vector<Node> particles;
    particles.reserve(numOfParticles);

    for (int i = 0; i < numOfParticles; i++)
    {
        Node* node = createNode(shaderio::PrimType::Sphere);

        node->gp.position =
            glm::vec3(i % 10, i / 100, (i / 10) % 10)
            * glm::vec3(0.2f, 0.3f, 0.2f)
            + glm::vec3(-1.0f, -0.5f, -1.0f);

        node->gp.scale = 0.2f;
        node->sdp.combOp =
            static_cast<int>(CombinationOp::Union) + 2;
        node->sdp.smoothness = 0.04f;
        node->gp.mat = 4;

        node->pyp.physicsActive = true;
        node->pyp.prev_position = node->gp.position;

        updateNodeData(node);

        particles.push_back(*node);
    }

    m_root.insert(m_root.end(), particles.begin(), particles.end());

    setupDone = true;
}

void Scene::dynamicTestUpdateOrbital(float time){
  struct orbitalScene  {
    std::string saveFile;
    std::string name;
    glm::vec3 offset;
    float eyeLevel;
  };

  const std::vector<orbitalScene> scenes = {
    {"menger_engine.json","menger",{3,3,3},1.0},
    {"reef_engine.json","reef",{2,2,2},0.0},
    {"village_engine.json","village",{2,2,2},1.0},
    {"cathedral_engine.json","cathedral",{2,2,2},1.0},
    {"city_engine.json","city",{5,5,5},2.0},
  };

  const int numWarmUpFrames = 50;
  const float animSpeed = 1/5.0;
  const int numSnapShots = 10;

  static int currentScene = 0;
  static int currentWarmUpFrames = 0;
  static int currentSnapshot = 0;
  static float timeAtAnimStart = 0.0;

  std::string name = "test_orbital_abalation_"+std::to_string(CURRENT_ABLATION)+".txt";
  static ofstream output(name);

  if(currentScene>=scenes.size()) return;

  if(currentWarmUpFrames<numWarmUpFrames){
    if(currentWarmUpFrames == 0){
      loadFromFile(scenes[currentScene].saveFile);
    }

    if(currentWarmUpFrames == numWarmUpFrames-1){
      timeAtAnimStart=time;
    }

    currentWarmUpFrames++;
  }else{
    float delta = (time-timeAtAnimStart)*animSpeed;
    float norm = (delta/1.0);

    float x = glm::cos(2.0f*glm::pi<float>()*norm);
    float z = glm::sin(2.0f*glm::pi<float>()*norm);
    auto camera = nvgui::GetCameras()[0];
    camera.eye = scenes[currentScene].offset*glm::vec3(x,1,z);
    camera.ctr.y = scenes[currentScene].eyeLevel;
    m_cameraManip->setCamera(camera);

    if(norm>1.0){
      float normC = norm-1.0;
      if(float(currentSnapshot)/numSnapShots<norm-1.0){
        recordSnapshot(output, scenes[currentScene].name, 0);
        currentSnapshot++;
      }
    }

    if(norm>2.0){
      currentWarmUpFrames=0;
      currentSnapshot=0;
      currentScene++;
    }
  }

}

void Scene::recordSnapshot(std::ofstream& output, std::string phase, int numObjects){
  std::vector<nvutils::ProfilerTimeline::Snapshot> frameSnapshots;
  std::vector<nvutils::ProfilerTimeline::Snapshot> asyncSnapshots;
  m_profiler->getSnapshots(frameSnapshots, asyncSnapshots);

  output<<"Phase,"<<phase<<",NumObjects,"<<numObjects;
  for(auto& snapshot: frameSnapshots){
    for(int i = 0; i<snapshot.timerNames.size(); i++){
      auto& timerName = snapshot.timerNames[i];
      auto& timerInfo = snapshot.timerInfos[i];

      output<<","<<timerName<<","<<timerInfo.gpu.average;
    }
  }
  output<<endl;
}

void Scene::setSceneObjects(int preset, int numOfParticles) {
  LOGI("Testing %d objects\n",numOfParticles);
  shaderio::PrimType type = shaderio::PrimType::Box;
  switch (preset) {
    case 0: type = shaderio::PrimType::Box; break;
    case 1: type = shaderio::PrimType::Cylinder; break;
    case 2: type = shaderio::PrimType::Box; break;
    case 3: case 4:
      type = shaderio::PrimType::Sphere; break;
  }

  // Delete old
  for(auto& node:m_root)
    m_removeList.push_back(node.gp.bbox);
  m_root.clear();
  m_root.reserve(numOfParticles);
  m_selected = -1;

  // Create new
  for(int i = 0; i<numOfParticles; i++){
    if(preset == 2){
      float r = randomFloat1();
      shaderio::PrimType types[] = {shaderio::PrimType::Box,shaderio::PrimType::Cone, shaderio::PrimType::Cylinder, shaderio::PrimType::Sphere, shaderio::PrimType::Torus};
      type = types[int(r*5.0)];
    }
    Node *particle = createNode(type);
    particle->gp.scale = 0.2;
    particle->gp.position = glm::vec3(0.0);
    particle->gp.rotation = glm::vec3(0.0);
    if(preset != 4){
      particle->sdp.combOp = (int)CombinationOp::Union;
      particle->sdp.smoothness = 0.0;
    }else{
      particle->sdp.combOp = (int)CombinationOp::Union + 2;
      particle->sdp.smoothness = 0.02;
    }
    particle->gp.mat = int(randomFloat1()*4.0)+1;
    updateNodeData(particle);
    addNode(particle);
  }

  m_selected = -1;
}

void Scene::animateParticlesChess(float time, int numObjects) {
  const float speed = 1.0f;

  const float range = 50.0f;
  const glm::vec3 domainMin(-range, -1.0f, -range);
  const glm::vec3 domainMax(range, 1.0f, range);

  int gridSize = static_cast<int>(glm::ceil(glm::sqrt(float(numObjects))));

  glm::vec3 domain = domainMax - domainMin;

  float spacingX = domain.x / gridSize;
  float spacingZ = domain.z / gridSize;

#pragma omp parallel for schedule(static)
  for (int i = 0; i < m_root.size(); i++) {
    Node &n = m_root[i];

    int row = i / gridSize;
    int col = i % gridSize;

    float x = domainMin.x + (col + 0.5f) * spacingX;
    float z = domainMin.z + (row + 0.5f) * spacingZ;
    float y = glm::sin(time * speed + i) * (domain.y / 2.0f);

    n.gp.position = glm::vec3(x, y, z);

    updateNodeData(&n);
  }
}

void Scene::animateParticlesBox(float time, glm::vec3 domainMin, glm::vec3 domainMax) {
  const float speed = 1.0;

#pragma omp parallel for schedule(static)
  for (int i = 0; i < m_root.size(); i++) {
    Node &n = m_root[i];
    n.gp.position = particlePosition(i, time, speed, domainMin, domainMax);
    n.gp.rotation = particleRotation(i, time, speed);
    updateNodeData(&n);
  }
}
