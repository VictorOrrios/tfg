#pragma once

#include <glm/ext/matrix_float4x4.hpp>
#include <glm/ext/vector_float3.hpp>
#include <glm/ext/vector_int3_sized.hpp>
#include <glm/gtx/quaternion.hpp>
#include "nvutils/bounding_box.hpp"
#include <imgui.h>
#include <string>
#include <vector>
#include "../shaders/shaderio.h"
#include <nvvk/profiler_vk.hpp>
#include "ImGuizmo.h"
#include <nvgui/camera.hpp>

static constexpr const char * PrimTypeNames[] = {
    "Empty", "Box", "Sphere", "Torus", "Snowman", "Plane", "Cylinder", "Cone"
};

static constexpr const char *CombinationOpNames[] = {
  "Union", "Substraction"
};

static constexpr const char *RepetitionOpnames[] = {
    "None", "Limited repetition", "Unlimited repetition"
  };

static constexpr const char *DeformationOpNames[] = {
  "None", "Elongate",
};

static constexpr const char *MorphPrimNames[] = {
  "Box", "Sphere", "Torus", "Snowman",
};

static constexpr const char *UserActionNames[] = {
  "None", "Launch", "Carve", "Tunnel",
};

static constexpr const char *MaterialTypeNames[] = {
  "Normal", "Debug", "Terrain",
};

class Scene {
public:
  enum class CombinationOp { Union, Substraction };
  enum class RepetitionOp { NoneOP, LimRepetition, IlimRepetition };
  enum class DeformationOp { NoneOP, Elongate };
  enum class UserAction { NoneAction, Launch, Carve, Tunnel };

  struct GeneralParams{
    shaderio::PrimType type;
    int mat;
    glm::vec3 position;
    glm::quat rotation;
    glm::mat4 tInv;
    float scale;
    nvutils::Bbox bbox;
    nvutils::Bbox prevBbox;
    float margin = 0.0f;
  };

  struct GuizmoParams{
    ImGuizmo::OPERATION guizmoOp;
    ImGuizmo::MODE guizmoMode;
    glm::mat4 matrix;
  };

  struct PhysicsParams {
    bool physicsActive;
    float density;
    float inv_mass;
    glm::vec3 prev_position;
    glm::quat inv_rotation;
    glm::quat prev_rotation;
    glm::vec3 vel;
    glm::vec3 omega;
    glm::vec3 inv_inertia;
    glm::vec3 pos_diff;
    glm::vec3 pos_delta;
    glm::vec3 omega_delta;
  };

  struct SDFParams {
    float roundness;
    int combOp;
    float smoothness;
    int repOp;
    glm::vec3 spacing;
    glm::i32vec3 limit;
    int defOp;
    glm::vec3 defP;
    int octaves;
    glm::vec4 terrain;
    int morphPrim;
    float morph;
    glm::vec4 primMod;
    glm::vec4 bevel;
    glm::vec2 round;
  };

  struct Node {
    uint32_t id;
    bool needsRefresh;
    bool needsRemoval;
    GeneralParams gp;
    SDFParams     sdp;
    PhysicsParams pyp;
    GuizmoParams  gzp;
  };

  struct Material {
    uint32_t id;
    std::string name;
    glm::vec3 albedo;
    float shininess;
    float roughness;
    float metalness;
    int type;
  };

  Scene();
  void linkProfiler(nvutils::ProfilerManager* p){ m_profiler=p; }
  void linkCameraManip(nvutils::CameraManipulator* c){ m_cameraManip=c; }

  void draw();
  void drawGuizmo(ImVec2 viewportPos, ImVec2 viewportSize, glm::mat4 cameraView, glm::mat4 cameraProjection);

  void simulate(float dts, int substeps);
  void processDynamicObjects(std::vector<shaderio::DynamicObject> data);

  void doTest(float time);
  void dynamicTestUpdateChess(float time);
  void dynamicTestUpdateBox(float time);
  void dynamicTestUpdatePhysics(float time);
  void dynamicTestUpdateOrbital(float time);
  void dynamicTestUpdateUltraExtense(float time);
  void setSceneObjects(int preset, int numOfParticles);
  void animateParticlesChess(float time, int numObjects);
  void animateParticlesBox(float time, glm::vec3 domainMin, glm::vec3 domainMax);
  void recordSnapshot(std::ofstream& output, std::string phase, int numObjects);

  void userAction(glm::vec3 pos, glm::vec3 dir, float dts);
  void drawUserActionMenu();

  bool saveToFile(const std::string& path);
  bool loadFromFile(const std::string& path);

  std::vector<float> generateDenseGrid();
  void flushDeletedNodes();
  std::vector<nvutils::Bbox> getAllBboxes();
  std::vector<shaderio::SceneObject> getObjects();
  std::vector<shaderio::DynamicObject> getDynamicObjects();
  std::vector<shaderio::Material> getMaterials();
  std::vector<shaderio::BuildJob> getBuildJobs(glm::ivec3 currCamId0, glm::ivec3 prevCamId0);
  std::vector<shaderio::BuildJob> getBuildJobs2(glm::ivec3 currCamId0, glm::ivec3 prevCamId0);
  std::vector<shaderio::BuildJob> getDenseBuildJobs(glm::ivec3 currCamId0, glm::ivec3 prevCamId0);

  bool m_needsRefresh = true;
  bool m_usingGuizmo = false;

private:
  std::string PrimTypeToString(shaderio::PrimType type);
  std::string getLabel(Node *n);
  std::string getLabel(Material mat);
  uint32_t getNextId();

  void drawPrimitives();
  void drawButtonGroup();
  void drawNodeParams();

  void drawMaterials();
  void drawMaterialParams();

  void deleteSelected();
  void addNode(shaderio::PrimType t);
  void addNode(Node*);
  Node* createNode(shaderio::PrimType t);

  Material createMaterial();
  int addMaterial(Material mat);

  void solveCollisionConstraint(int nodeIdx, float compliance, float dt);
  float sphereTrace(glm::vec3 orig, glm::vec3 dir);
  float sphereTraceTerrain(glm::vec3 orig, glm::vec3 dir);

  void updateNodeData(Node *n);
  void updateNodePysicsData(Node *n);
  void markRefresh(Node* n);
  void generateMatrix(Node *n);
  void generateBBox(Node *n);
  void updateMargins();
  float map(glm::vec3 p, int objIdxExcluded = -1);
  float mapTerrain(glm::vec3 p);
  glm::vec3 evalNormal(glm::vec3 p, int objIdxExcluded = -1);

  std::vector<shaderio::BuildJob> createBaseBuildJobs(nvutils::Bbox aabb, glm::ivec3 camId0);
  std::vector<shaderio::BuildJob> createCamBuildJobs(glm::ivec3 currCamId0, glm::ivec3 prevCamId0);
  std::vector<shaderio::BuildJob> splitBuildJob(shaderio::BuildJob buildJ, glm::ivec3 camId0);
  void markDirtyChunks(shaderio::BuildJob job, glm::ivec3 camId0);
  void markDirtyChunksInto(const shaderio::BuildJob& job, glm::ivec3 camId0,
                                  std::vector<std::vector<bool>>& dirty) const;
  std::vector<shaderio::BuildJob> dirtyChunksToBuildJobs(glm::ivec3 camId0);

  std::vector<Node> m_root;
  std::vector<Material> m_mat;
  std::vector<nvutils::Bbox> m_removeList;
  std::array<std::vector<bool>, CLIPMAP_LEVELS> m_dirtyChunks;
  int m_selected = -1;
  int m_selectedMat = -1;
  uint32_t m_nextID = 1;

  int m_userAction = int(UserAction::Launch);
  float m_userActionDelay = 0.1f;
  float m_userActionSize = 0.2f;
  float m_launchForce = 5.0f;
  int m_userActionPrimitive = int(shaderio::PrimType::Box);
  float m_lastUserAction = -1.0;
  bool m_ignoreNextDynamicUpdate = false;
  nvutils::ProfilerManager* m_profiler;
  nvutils::CameraManipulator* m_cameraManip;

  glm::vec3 m_gravity = glm::vec3(0.0f,-9.8f,0.0f);
};
