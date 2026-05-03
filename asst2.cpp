////////////////////////////////////////////////////////////////////////
//
//   Harvard University
//   CS175 : Computer Graphics
//   Professor Steven Gortler
//
////////////////////////////////////////////////////////////////////////

#include <vector>
#include <string>
#include <memory>
#include <stdexcept>
#include <algorithm>
#include <cmath>
#include <iostream>
#ifdef _WIN32
#  include <conio.h>
#endif
#if __GNUG__
#   include <tr1/memory>
#endif

#include <GL/glew.h>
#ifdef __MAC__
#   include <GLUT/freeglut.h>
#else
#   include <GL/freeglut.h>
#endif

#include "cvec.h"
#include "matrix4.h"
#include "geometrymaker.h"
#include "ppm.h"
#include "glsupport.h"

using namespace std;      // for string, vector, iostream, and other standard C++ stuff
using namespace tr1; // for shared_ptr

// G L O B A L S ///////////////////////////////////////////////////

// --------- IMPORTANT --------------------------------------------------------
// Before you start working on this assignment, set the following variable
// properly to indicate whether you want to use OpenGL 2.x with GLSL 1.0 or
// OpenGL 3.x+ with GLSL 1.3.
//
// Set g_Gl2Compatible = true to use GLSL 1.0 and g_Gl2Compatible = false to
// use GLSL 1.3. Make sure that your machine supports the version of GLSL you
// are using. In particular, on Mac OS X currently there is no way of using
// OpenGL 3.x with GLSL 1.3 when GLUT is used.
//
// If g_Gl2Compatible=true, shaders with -gl2 suffix will be loaded.
// If g_Gl2Compatible=false, shaders with -gl3 suffix will be loaded.
// To complete the assignment you only need to edit the shader files that get
// loaded
// ----------------------------------------------------------------------------
static const bool g_Gl2Compatible = false;


static const float g_frustMinFov = 60.0;  // A minimal of 60 degree field of view
static float g_frustFovY = g_frustMinFov; // FOV in y direction (updated by updateFrustFovY)

static const float g_frustNear = -0.1;    // near plane
static const float g_frustFar = -50.0;    // far plane
static const float g_groundY = -2.0;      // y coordinate of the ground
static const float g_groundSize = 10.0;   // half the ground length

static int g_windowWidth = 512;
static int g_windowHeight = 512;
static bool g_mouseClickDown = false;    // is the mouse button pressed
static bool g_mouseLClickButton, g_mouseRClickButton, g_mouseMClickButton;
static int g_mouseClickX, g_mouseClickY; // coordinates for mouse click event
static int g_activeShader = 0;

struct ShaderState {
  GlProgram program;

  // Handles to uniform variables
  GLint h_uLight, h_uLight2;
  GLint h_uProjMatrix;
  GLint h_uModelViewMatrix;
  GLint h_uNormalMatrix;
  GLint h_uColor;

  // Handles to vertex attributes
  GLint h_aPosition;
  GLint h_aNormal;

  ShaderState(const char* vsfn, const char* fsfn) {
    readAndCompileShader(program, vsfn, fsfn);

    const GLuint h = program; // short hand

    // Retrieve handles to uniform variables
    h_uLight = safe_glGetUniformLocation(h, "uLight");
    h_uLight2 = safe_glGetUniformLocation(h, "uLight2");
    h_uProjMatrix = safe_glGetUniformLocation(h, "uProjMatrix");
    h_uModelViewMatrix = safe_glGetUniformLocation(h, "uModelViewMatrix");
    h_uNormalMatrix = safe_glGetUniformLocation(h, "uNormalMatrix");
    h_uColor = safe_glGetUniformLocation(h, "uColor");

    // Retrieve handles to vertex attributes
    h_aPosition = safe_glGetAttribLocation(h, "aPosition");
    h_aNormal = safe_glGetAttribLocation(h, "aNormal");

    if (!g_Gl2Compatible)
      glBindFragDataLocation(h, 0, "fragColor");
    checkGlErrors();
  }

};

static const int g_numShaders = 2;
static const char * const g_shaderFiles[g_numShaders][2] = {
  {"./shaders/basic-gl3.vshader", "./shaders/diffuse-gl3.fshader"},
  {"./shaders/basic-gl3.vshader", "./shaders/solid-gl3.fshader"}
};
static const char * const g_shaderFilesGl2[g_numShaders][2] = {
  {"./shaders/basic-gl2.vshader", "./shaders/diffuse-gl2.fshader"},
  {"./shaders/basic-gl2.vshader", "./shaders/solid-gl2.fshader"}
};
static vector<shared_ptr<ShaderState> > g_shaderStates; // our global shader states

// --------- Geometry

// Macro used to obtain relative offset of a field within a struct
#define FIELD_OFFSET(StructType, field) &(((StructType *)0)->field)

// A vertex with floating point position and normal
struct VertexPN {
  Cvec3f p, n;

  VertexPN() {}
  VertexPN(float x, float y, float z,
           float nx, float ny, float nz)
    : p(x,y,z), n(nx, ny, nz)
  {}

  // Define copy constructor and assignment operator from GenericVertex so we can
  // use make* functions from geometrymaker.h
  VertexPN(const GenericVertex& v) {
    *this = v;
  }

  VertexPN& operator = (const GenericVertex& v) {
    p = v.pos;
    n = v.normal;
    return *this;
  }
};

struct Geometry {
  GlBufferObject vbo, ibo;
  int vboLen, iboLen;

  Geometry(VertexPN *vtx, unsigned short *idx, int vboLen, int iboLen) {
    this->vboLen = vboLen;
    this->iboLen = iboLen;

    // Now create the VBO and IBO
    glBindBuffer(GL_ARRAY_BUFFER, vbo);
    glBufferData(GL_ARRAY_BUFFER, sizeof(VertexPN) * vboLen, vtx, GL_STATIC_DRAW);

    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, ibo);
    glBufferData(GL_ELEMENT_ARRAY_BUFFER, sizeof(unsigned short) * iboLen, idx, GL_STATIC_DRAW);
  }

  void draw(const ShaderState& curSS) {
    // Enable the attributes used by our shader
    safe_glEnableVertexAttribArray(curSS.h_aPosition);
    safe_glEnableVertexAttribArray(curSS.h_aNormal);

    // bind vbo
    glBindBuffer(GL_ARRAY_BUFFER, vbo);
    safe_glVertexAttribPointer(curSS.h_aPosition, 3, GL_FLOAT, GL_FALSE, sizeof(VertexPN), FIELD_OFFSET(VertexPN, p));
    safe_glVertexAttribPointer(curSS.h_aNormal, 3, GL_FLOAT, GL_FALSE, sizeof(VertexPN), FIELD_OFFSET(VertexPN, n));

    // bind ibo
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, ibo);

    // draw!
    glDrawElements(GL_TRIANGLES, iboLen, GL_UNSIGNED_SHORT, 0);

    // Disable the attributes used by our shader
    safe_glDisableVertexAttribArray(curSS.h_aPosition);
    safe_glDisableVertexAttribArray(curSS.h_aNormal);
  }
};


// Vertex buffer and index buffer associated with the ground, cube, and sphere geometry
static shared_ptr<Geometry> g_ground, g_cube, g_sphere;

// --------- Scene

static const Cvec3 g_light1(2.0, 3.0, 14.0), g_light2(-2, -3.0, -5.0);  // define two lights positions in world space
static Matrix4 g_skyRbt = Matrix4::makeTranslation(Cvec3(0.0, 0.25, 4.0));

enum TransformerForm {
  FORM_ROBOT,
  FORM_CAR,
  FORM_PLANE,
  FORM_BOAT
};

enum RobotPart {
  PART_BODY,
  PART_LEFT_ARM,
  PART_RIGHT_ARM,
  PART_LEFT_LEG,
  PART_RIGHT_LEG,
  PART_WHEELS,
  PART_PROPELLER,
  PART_DOORS,
  PART_COUNT
};

class Transformer {
public:
  TransformerForm form;
  TransformerForm sourceForm;
  TransformerForm targetForm;
  RobotPart selectedPart;
  bool transforming;
  bool moving;
  bool greeting;
  bool firing;
  double transformT;
  double walkT;
  double worldX;
  double worldZ;
  double yaw;
  double armAngle[2];
  double legAngle[2];
  double wheelAngle;
  double propellerAngle;
  double doorAngle;
  double greetingT;
  double firingT;
  Cvec3f baseColor;
  Cvec3f accentColor;

  Transformer()
    : form(FORM_ROBOT), sourceForm(FORM_ROBOT), targetForm(FORM_ROBOT), selectedPart(PART_BODY),
      transforming(false), moving(false), greeting(false), firing(false),
      transformT(1.0), walkT(0.0), worldX(0.0), worldZ(0.0), yaw(0.0),
      wheelAngle(0.0), propellerAngle(0.0), doorAngle(0.0),
      greetingT(0.0), firingT(0.0),
      baseColor(0.15f, 0.38f, 0.95f), accentColor(0.95f, 0.18f, 0.10f) {
    armAngle[0] = armAngle[1] = 0.0;
    legAngle[0] = legAngle[1] = 0.0;
  }

  void startTransform(TransformerForm nextForm) {
    if (nextForm == form && !transforming)
      return;
    sourceForm = form;
    targetForm = nextForm;
    transforming = true;
    transformT = 0.0;
  }

  void adjustSelected(double delta) {
    switch (selectedPart) {
    case PART_LEFT_ARM: armAngle[0] += delta; break;
    case PART_RIGHT_ARM: armAngle[1] += delta; break;
    case PART_LEFT_LEG: legAngle[0] += delta; break;
    case PART_RIGHT_LEG: legAngle[1] += delta; break;
    case PART_WHEELS: wheelAngle += delta * 6.0; break;
    case PART_PROPELLER: propellerAngle += delta * 8.0; break;
    case PART_DOORS:
      doorAngle = std::max(0.0, std::min(80.0, doorAngle + delta));
      break;
    default:
      yaw += delta;
      break;
    }
  }

  void cycleColor() {
    static int colorIndex = 0;
    const Cvec3f palettes[][2] = {
      {Cvec3f(0.15f, 0.38f, 0.95f), Cvec3f(0.95f, 0.18f, 0.10f)},
      {Cvec3f(0.10f, 0.70f, 0.45f), Cvec3f(0.98f, 0.80f, 0.18f)},
      {Cvec3f(0.70f, 0.18f, 0.85f), Cvec3f(0.10f, 0.90f, 0.95f)},
      {Cvec3f(0.92f, 0.92f, 0.92f), Cvec3f(0.05f, 0.08f, 0.12f)}
    };
    colorIndex = (colorIndex + 1) % 4;
    baseColor = palettes[colorIndex][0];
    accentColor = palettes[colorIndex][1];
  }

  void update(double dt) {
    if (transforming) {
      transformT += dt * 0.85;
      if (transformT >= 1.0) {
        transformT = 1.0;
        transforming = false;
        form = targetForm;
      }
    }

    if (moving) {
      walkT += dt * 5.0;
      worldX += std::sin(yaw * CS175_PI / 180.0) * dt * 1.4;
      worldZ -= std::cos(yaw * CS175_PI / 180.0) * dt * 1.4;
      wheelAngle += dt * 420.0;
      propellerAngle += dt * 700.0;
    }

    if (greeting) {
      greetingT += dt;
      armAngle[1] = 55.0 + std::sin(greetingT * 12.0) * 28.0;
      if (greetingT > 2.5) {
        greeting = false;
        greetingT = 0.0;
      }
    }

    if (firing) {
      firingT += dt;
      if (firingT > 0.65) {
        firing = false;
        firingT = 0.0;
      }
    }
  }

  const char* formName() const {
    switch (form) {
    case FORM_CAR: return "Auto";
    case FORM_PLANE: return "Avion";
    case FORM_BOAT: return "Barco";
    default: return "Robot";
    }
  }

  const char* selectedName() const {
    switch (selectedPart) {
    case PART_LEFT_ARM: return "Brazo izquierdo";
    case PART_RIGHT_ARM: return "Brazo derecho";
    case PART_LEFT_LEG: return "Pierna izquierda";
    case PART_RIGHT_LEG: return "Pierna derecha";
    case PART_WHEELS: return "Ruedas";
    case PART_PROPELLER: return "Helice";
    case PART_DOORS: return "Puertas";
    default: return "Cuerpo";
    }
  }
};

static Transformer g_bot;
static Cvec3 g_environmentOffset(0.0, 0.0, 0.0);
static double g_lastFrameTime = 0.0;

///////////////// END OF G L O B A L S //////////////////////////////////////////////////




static void initGround() {
  // A x-z plane at y = g_groundY of dimension [-g_groundSize, g_groundSize]^2
  VertexPN vtx[4] = {
    VertexPN(-g_groundSize, g_groundY, -g_groundSize, 0, 1, 0),
    VertexPN(-g_groundSize, g_groundY,  g_groundSize, 0, 1, 0),
    VertexPN( g_groundSize, g_groundY,  g_groundSize, 0, 1, 0),
    VertexPN( g_groundSize, g_groundY, -g_groundSize, 0, 1, 0),
  };
  unsigned short idx[] = {0, 1, 2, 0, 2, 3};
  g_ground.reset(new Geometry(&vtx[0], &idx[0], 4, 6));
}

static void initCubes() {
  int ibLen, vbLen;
  getCubeVbIbLen(vbLen, ibLen);

  // Temporary storage for cube geometry
  vector<VertexPN> vtx(vbLen);
  vector<unsigned short> idx(ibLen);

  makeCube(1, vtx.begin(), idx.begin());
  g_cube.reset(new Geometry(&vtx[0], &idx[0], vbLen, ibLen));
}

static void initSphere() {
  int ibLen, vbLen;
  getSphereVbIbLen(20, 20, vbLen, ibLen);

  // Temporary storage for sphere geometry
  vector<VertexPN> vtx(vbLen);
  vector<unsigned short> idx(ibLen);

  makeSphere(1.1f, 20, 20, vtx.begin(), idx.begin());
  g_sphere.reset(new Geometry(&vtx[0], &idx[0], vbLen, ibLen));
}

// takes a projection matrix and send to the the shaders
static void sendProjectionMatrix(const ShaderState& curSS, const Matrix4& projMatrix) {
  GLfloat glmatrix[16];
  projMatrix.writeToColumnMajorMatrix(glmatrix); // send projection matrix
  safe_glUniformMatrix4fv(curSS.h_uProjMatrix, glmatrix);
}

// takes MVM and its normal matrix to the shaders
static void sendModelViewNormalMatrix(const ShaderState& curSS, const Matrix4& MVM, const Matrix4& NMVM) {
  GLfloat glmatrix[16];
  MVM.writeToColumnMajorMatrix(glmatrix); // send MVM
  safe_glUniformMatrix4fv(curSS.h_uModelViewMatrix, glmatrix);

  NMVM.writeToColumnMajorMatrix(glmatrix); // send NMVM
  safe_glUniformMatrix4fv(curSS.h_uNormalMatrix, glmatrix);
}

// update g_frustFovY from g_frustMinFov, g_windowWidth, and g_windowHeight
static void updateFrustFovY() {
  if (g_windowWidth >= g_windowHeight)
    g_frustFovY = g_frustMinFov;
  else {
    const double RAD_PER_DEG = 0.5 * CS175_PI/180;
    g_frustFovY = atan2(sin(g_frustMinFov * RAD_PER_DEG) * g_windowHeight / g_windowWidth, cos(g_frustMinFov * RAD_PER_DEG)) / RAD_PER_DEG;
  }
}

static Matrix4 makeProjectionMatrix() {
  return Matrix4::makeProjection(
           g_frustFovY, g_windowWidth / static_cast <double> (g_windowHeight),
           g_frustNear, g_frustFar);
}

static Cvec3f highlightedColor(const Cvec3f& color, RobotPart part) {
  if (g_bot.selectedPart != part)
    return color;
  return Cvec3f(1.0f, 1.0f, 0.15f);
}

static void drawGeometry(const ShaderState& curSS, const Matrix4& invEyeRbt,
                         const Matrix4& modelRbt, const Cvec3f& color,
                         shared_ptr<Geometry> geometry) {
  Matrix4 MVM = invEyeRbt * modelRbt;
  Matrix4 NMVM = normalMatrix(MVM);
  sendModelViewNormalMatrix(curSS, MVM, NMVM);
  safe_glUniform3f(curSS.h_uColor, color[0], color[1], color[2]);
  geometry->draw(curSS);
}

static void drawCubePart(const ShaderState& curSS, const Matrix4& invEyeRbt,
                         const Matrix4& parent, const Cvec3& pos,
                         const Cvec3& scale, const Cvec3f& color,
                         RobotPart part = PART_BODY) {
  Matrix4 modelRbt = parent * Matrix4::makeTranslation(pos) * Matrix4::makeScale(scale);
  drawGeometry(curSS, invEyeRbt, modelRbt, highlightedColor(color, part), g_cube);
}

static void drawSpherePart(const ShaderState& curSS, const Matrix4& invEyeRbt,
                           const Matrix4& parent, const Cvec3& pos,
                           const Cvec3& scale, const Cvec3f& color,
                           RobotPart part = PART_BODY) {
  Matrix4 modelRbt = parent * Matrix4::makeTranslation(pos) * Matrix4::makeScale(scale);
  drawGeometry(curSS, invEyeRbt, modelRbt, highlightedColor(color, part), g_sphere);
}

static double vehicleBlend() {
  if (g_bot.sourceForm == FORM_ROBOT && g_bot.transforming)
    return g_bot.transformT;
  if (g_bot.sourceForm != FORM_ROBOT && g_bot.targetForm == FORM_ROBOT && g_bot.transforming)
    return 1.0 - g_bot.transformT;
  if (g_bot.form != FORM_ROBOT)
    return 1.0;
  return 0.0;
}

static TransformerForm visibleVehicleForm() {
  if (g_bot.sourceForm == FORM_ROBOT && g_bot.transforming)
    return g_bot.targetForm;
  if (g_bot.transforming)
    return g_bot.sourceForm;
  return g_bot.form;
}

static void drawWheel(const ShaderState& curSS, const Matrix4& invEyeRbt,
                      const Matrix4& parent, const Cvec3& pos, double side) {
  Matrix4 wheelRbt = parent
    * Matrix4::makeTranslation(pos)
    * Matrix4::makeXRotation(90.0)
    * Matrix4::makeZRotation(g_bot.wheelAngle)
    * Matrix4::makeScale(Cvec3(0.28, 0.28, 0.12));
  drawGeometry(curSS, invEyeRbt, wheelRbt,
               highlightedColor(Cvec3f(0.02f, 0.02f, 0.025f), PART_WHEELS), g_sphere);

  drawCubePart(curSS, invEyeRbt, parent, pos + Cvec3(0.0, side * 0.01, 0.0),
               Cvec3(0.08, 0.08, 0.16), Cvec3f(0.85f, 0.85f, 0.88f), PART_WHEELS);
}

static void drawRobotArm(const ShaderState& curSS, const Matrix4& invEyeRbt,
                         const Matrix4& bodyRbt, double side, double angle,
                         RobotPart part) {
  Matrix4 shoulder = bodyRbt
    * Matrix4::makeTranslation(Cvec3(side * 0.78, 0.72, 0.0))
    * Matrix4::makeZRotation(side * angle);
  drawCubePart(curSS, invEyeRbt, shoulder, Cvec3(side * 0.15, -0.42, 0.0),
               Cvec3(0.24, 0.74, 0.26), g_bot.accentColor, part);
  drawSpherePart(curSS, invEyeRbt, shoulder, Cvec3(side * 0.15, -0.86, 0.0),
                 Cvec3(0.18, 0.18, 0.18), Cvec3f(0.85f, 0.85f, 0.90f), part);
}

static void drawRobotLeg(const ShaderState& curSS, const Matrix4& invEyeRbt,
                         const Matrix4& bodyRbt, double side, double angle,
                         RobotPart part) {
  Matrix4 hip = bodyRbt
    * Matrix4::makeTranslation(Cvec3(side * 0.28, -0.68, 0.0))
    * Matrix4::makeXRotation(angle);
  drawCubePart(curSS, invEyeRbt, hip, Cvec3(0.0, -0.50, 0.0),
               Cvec3(0.30, 0.88, 0.32), g_bot.baseColor, part);
  drawCubePart(curSS, invEyeRbt, hip, Cvec3(0.0, -1.00, -0.12),
               Cvec3(0.38, 0.18, 0.58), g_bot.accentColor, part);
}

static void drawRobot(const ShaderState& curSS, const Matrix4& invEyeRbt,
                      const Matrix4& baseRbt) {
  const double walkSwing = g_bot.moving ? std::sin(g_bot.walkT) * 22.0 : 0.0;
  Matrix4 bodyRbt = baseRbt;

  drawCubePart(curSS, invEyeRbt, bodyRbt, Cvec3(0.0, 0.15, 0.0),
               Cvec3(1.05, 1.45, 0.56), g_bot.baseColor, PART_BODY);
  drawCubePart(curSS, invEyeRbt, bodyRbt, Cvec3(0.0, 1.10, 0.0),
               Cvec3(0.70, 0.55, 0.55), Cvec3f(0.78f, 0.84f, 0.90f), PART_BODY);
  drawSpherePart(curSS, invEyeRbt, bodyRbt, Cvec3(-0.18, 1.15, 0.30),
                 Cvec3(0.08, 0.08, 0.08), Cvec3f(0.0f, 0.9f, 1.0f), PART_BODY);
  drawSpherePart(curSS, invEyeRbt, bodyRbt, Cvec3(0.18, 1.15, 0.30),
                 Cvec3(0.08, 0.08, 0.08), Cvec3f(0.0f, 0.9f, 1.0f), PART_BODY);

  drawRobotArm(curSS, invEyeRbt, bodyRbt, -1.0, g_bot.armAngle[0] + walkSwing, PART_LEFT_ARM);
  drawRobotArm(curSS, invEyeRbt, bodyRbt, 1.0, g_bot.armAngle[1] - walkSwing, PART_RIGHT_ARM);
  drawRobotLeg(curSS, invEyeRbt, bodyRbt, -1.0, g_bot.legAngle[0] - walkSwing, PART_LEFT_LEG);
  drawRobotLeg(curSS, invEyeRbt, bodyRbt, 1.0, g_bot.legAngle[1] + walkSwing, PART_RIGHT_LEG);

  drawWheel(curSS, invEyeRbt, bodyRbt, Cvec3(-0.70, -0.35, -0.35), -1.0);
  drawWheel(curSS, invEyeRbt, bodyRbt, Cvec3(0.70, -0.35, -0.35), 1.0);

  if (g_bot.greeting) {
    drawSpherePart(curSS, invEyeRbt, bodyRbt, Cvec3(0.0, 1.75, 0.0),
                   Cvec3(0.18, 0.18, 0.18), Cvec3f(1.0f, 0.95f, 0.10f), PART_BODY);
  }
}

static void drawVehicle(const ShaderState& curSS, const Matrix4& invEyeRbt,
                        const Matrix4& baseRbt, TransformerForm form) {
  if (form == FORM_CAR) {
    drawCubePart(curSS, invEyeRbt, baseRbt, Cvec3(0.0, -0.25, 0.0),
                 Cvec3(1.85, 0.48, 1.05), g_bot.baseColor, PART_BODY);
    drawCubePart(curSS, invEyeRbt, baseRbt, Cvec3(0.0, 0.18, -0.05),
                 Cvec3(0.95, 0.50, 0.82), g_bot.accentColor, PART_BODY);
    drawCubePart(curSS, invEyeRbt, baseRbt * Matrix4::makeYRotation(g_bot.doorAngle),
                 Cvec3(-1.00, 0.00, 0.28), Cvec3(0.10, 0.42, 0.54),
                 Cvec3f(0.80f, 0.90f, 1.0f), PART_DOORS);
    drawCubePart(curSS, invEyeRbt, baseRbt * Matrix4::makeYRotation(-g_bot.doorAngle),
                 Cvec3(1.00, 0.00, 0.28), Cvec3(0.10, 0.42, 0.54),
                 Cvec3f(0.80f, 0.90f, 1.0f), PART_DOORS);
    drawWheel(curSS, invEyeRbt, baseRbt, Cvec3(-0.72, -0.55, 0.55), -1.0);
    drawWheel(curSS, invEyeRbt, baseRbt, Cvec3(0.72, -0.55, 0.55), 1.0);
    drawWheel(curSS, invEyeRbt, baseRbt, Cvec3(-0.72, -0.55, -0.55), -1.0);
    drawWheel(curSS, invEyeRbt, baseRbt, Cvec3(0.72, -0.55, -0.55), 1.0);
  }
  else if (form == FORM_PLANE) {
    drawCubePart(curSS, invEyeRbt, baseRbt, Cvec3(0.0, -0.15, 0.0),
                 Cvec3(0.72, 0.58, 2.25), g_bot.baseColor, PART_BODY);
    drawCubePart(curSS, invEyeRbt, baseRbt, Cvec3(0.0, -0.10, 0.0),
                 Cvec3(2.75, 0.12, 0.78), g_bot.accentColor, PART_DOORS);
    drawCubePart(curSS, invEyeRbt, baseRbt, Cvec3(0.0, 0.15, 1.35),
                 Cvec3(0.34, 0.70, 0.20), g_bot.accentColor, PART_BODY);
    Matrix4 prop = baseRbt * Matrix4::makeTranslation(Cvec3(0.0, -0.10, -1.25))
      * Matrix4::makeZRotation(g_bot.propellerAngle);
    drawCubePart(curSS, invEyeRbt, prop, Cvec3(0.0, 0.0, 0.0),
                 Cvec3(1.00, 0.08, 0.08), Cvec3f(0.95f, 0.95f, 0.95f), PART_PROPELLER);
    drawCubePart(curSS, invEyeRbt, prop, Cvec3(0.0, 0.0, 0.0),
                 Cvec3(0.08, 1.00, 0.08), Cvec3f(0.95f, 0.95f, 0.95f), PART_PROPELLER);
  }
  else if (form == FORM_BOAT) {
    drawCubePart(curSS, invEyeRbt, baseRbt, Cvec3(0.0, -0.30, 0.0),
                 Cvec3(1.95, 0.48, 1.25), g_bot.baseColor, PART_BODY);
    drawCubePart(curSS, invEyeRbt, baseRbt, Cvec3(0.0, 0.15, -0.10),
                 Cvec3(1.10, 0.55, 0.72), Cvec3f(0.90f, 0.90f, 0.86f), PART_BODY);
    drawCubePart(curSS, invEyeRbt, baseRbt * Matrix4::makeZRotation(18.0),
                 Cvec3(-1.05, -0.25, 0.0), Cvec3(0.18, 0.52, 1.26),
                 g_bot.accentColor, PART_DOORS);
    drawCubePart(curSS, invEyeRbt, baseRbt * Matrix4::makeZRotation(-18.0),
                 Cvec3(1.05, -0.25, 0.0), Cvec3(0.18, 0.52, 1.26),
                 g_bot.accentColor, PART_DOORS);
    Matrix4 prop = baseRbt * Matrix4::makeTranslation(Cvec3(0.0, -0.30, 0.78))
      * Matrix4::makeZRotation(g_bot.propellerAngle);
    drawCubePart(curSS, invEyeRbt, prop, Cvec3(0.0, 0.0, 0.0),
                 Cvec3(0.82, 0.08, 0.08), Cvec3f(0.98f, 0.82f, 0.20f), PART_PROPELLER);
  }
}

static void drawShotEffect(const ShaderState& curSS, const Matrix4& invEyeRbt,
                           const Matrix4& baseRbt) {
  if (!g_bot.firing)
    return;
  const double pulse = 1.0 + std::sin(g_bot.firingT * 45.0) * 0.35;
  drawCubePart(curSS, invEyeRbt, baseRbt, Cvec3(0.0, 0.28, -1.70 - g_bot.firingT * 4.0),
               Cvec3(0.16 * pulse, 0.16 * pulse, 0.75),
               Cvec3f(1.0f, 0.25f, 0.02f), PART_BODY);
  drawSpherePart(curSS, invEyeRbt, baseRbt, Cvec3(0.0, 0.28, -2.30 - g_bot.firingT * 4.0),
                 Cvec3(0.25 * pulse, 0.25 * pulse, 0.25 * pulse),
                 Cvec3f(1.0f, 0.95f, 0.05f), PART_BODY);
}

static void drawTextLine(int x, int y, const string& text) {
  glRasterPos2i(x, y);
  for (size_t i = 0; i < text.size(); ++i)
    glutBitmapCharacter(GLUT_BITMAP_8_BY_13, text[i]);
}

static void drawHud() {
  glUseProgram(0);
  glDisable(GL_DEPTH_TEST);
  glMatrixMode(GL_PROJECTION);
  glPushMatrix();
  glLoadIdentity();
  glOrtho(0, g_windowWidth, 0, g_windowHeight, -1, 1);
  glMatrixMode(GL_MODELVIEW);
  glPushMatrix();
  glLoadIdentity();
  glColor3f(0.02f, 0.02f, 0.02f);

  drawTextLine(12, g_windowHeight - 22, string("Modo: ") + g_bot.formName() +
               " | Seleccion: " + g_bot.selectedName());
  drawTextLine(12, g_windowHeight - 42,
               "1-7 seleccionar | q/e mover | r robot | a auto | p avion | b barco");
  drawTextLine(12, g_windowHeight - 62,
               "flechas: girar/acercar/alejar | , . + - tambien");
  drawTextLine(12, g_windowHeight - 82,
               "boton derecho mueve entorno | m/x andar/parar | l saludo | d disparo");
  if (g_bot.greeting)
    drawTextLine(12, g_windowHeight - 102, "TRANSFORMER: Hola, profesor! Sistemas encendidos.");

  glPopMatrix();
  glMatrixMode(GL_PROJECTION);
  glPopMatrix();
  glMatrixMode(GL_MODELVIEW);
  glEnable(GL_DEPTH_TEST);
  glUseProgram(g_shaderStates[g_activeShader]->program);
}

static void moveEnvironment(double dx, double dz) {
  g_environmentOffset += Cvec3(dx, 0.0, dz);
}

static void drawStuff() {
  // short hand for current shader state
  const ShaderState& curSS = *g_shaderStates[g_activeShader];

  // build & send proj. matrix to vshader
  const Matrix4 projmat = makeProjectionMatrix();
  sendProjectionMatrix(curSS, projmat);

  // use the skyRbt as the eyeRbt
  const Matrix4 eyeRbt = g_skyRbt;
  const Matrix4 invEyeRbt = inv(eyeRbt);

  const Cvec3 eyeLight1 = Cvec3(invEyeRbt * Cvec4(g_light1, 1)); // g_light1 position in eye coordinates
  const Cvec3 eyeLight2 = Cvec3(invEyeRbt * Cvec4(g_light2, 1)); // g_light2 position in eye coordinates
  safe_glUniform3f(curSS.h_uLight, eyeLight1[0], eyeLight1[1], eyeLight1[2]);
  safe_glUniform3f(curSS.h_uLight2, eyeLight2[0], eyeLight2[1], eyeLight2[2]);

  // draw ground
  // ===========
  //
  const Matrix4 groundRbt = Matrix4::makeTranslation(g_environmentOffset);
  Matrix4 MVM = invEyeRbt * groundRbt;
  Matrix4 NMVM = normalMatrix(MVM);
  sendModelViewNormalMatrix(curSS, MVM, NMVM);
  safe_glUniform3f(curSS.h_uColor, 0.1, 0.95, 0.1); // set color
  g_ground->draw(curSS);

  Matrix4 botRbt = Matrix4::makeTranslation(Cvec3(g_bot.worldX, -0.28, g_bot.worldZ))
    * Matrix4::makeYRotation(g_bot.yaw);

  if (g_bot.transforming && g_bot.sourceForm != FORM_ROBOT && g_bot.targetForm != FORM_ROBOT) {
    const double t = g_bot.transformT;
    Matrix4 oldVehicleRbt = botRbt * Matrix4::makeTranslation(Cvec3(-0.35 * t, 0.0, 0.0))
      * Matrix4::makeScale(Cvec3(std::max(0.05, 1.0 - t), std::max(0.05, 1.0 - t), std::max(0.05, 1.0 - t)));
    Matrix4 newVehicleRbt = botRbt * Matrix4::makeTranslation(Cvec3(0.35 * (1.0 - t), 0.0, 0.0))
      * Matrix4::makeScale(Cvec3(std::max(0.05, t), std::max(0.05, t), std::max(0.05, t)));
    drawVehicle(curSS, invEyeRbt, oldVehicleRbt, g_bot.sourceForm);
    drawVehicle(curSS, invEyeRbt, newVehicleRbt, g_bot.targetForm);
  }
  else {
    const double blend = vehicleBlend();
    if (blend < 0.98) {
      Matrix4 robotRbt = botRbt * Matrix4::makeTranslation(Cvec3(0.0, blend * -0.35, 0.0))
        * Matrix4::makeScale(Cvec3(1.0 - blend * 0.12, 1.0 - blend * 0.22, 1.0));
      drawRobot(curSS, invEyeRbt, robotRbt);
    }

    if (blend > 0.02) {
      Matrix4 vehicleRbt = botRbt * Matrix4::makeTranslation(Cvec3(0.0, (1.0 - blend) * 0.45, 0.0))
        * Matrix4::makeScale(Cvec3(blend, blend, blend));
      drawVehicle(curSS, invEyeRbt, vehicleRbt, visibleVehicleForm());
    }
  }

  drawShotEffect(curSS, invEyeRbt, botRbt);
  drawHud();
}

static void display() {
  glUseProgram(g_shaderStates[g_activeShader]->program);
  glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);                   // clear framebuffer color&depth

  drawStuff();

  glutSwapBuffers();                                    // show the back buffer (where we rendered stuff)

  checkGlErrors();
}

static void reshape(const int w, const int h) {
  g_windowWidth = w;
  g_windowHeight = h;
  glViewport(0, 0, w, h);
  cerr << "Size of window is now " << w << "x" << h << endl;
  updateFrustFovY();
  glutPostRedisplay();
}

static void motion(const int x, const int y) {
  const double dx = x - g_mouseClickX;
  const double dy = g_windowHeight - y - 1 - g_mouseClickY;

  if (g_mouseRClickButton && !g_mouseLClickButton) {
    moveEnvironment(dx * 0.02, -dy * 0.02);
    glutPostRedisplay();
  }

  g_mouseClickX = x;
  g_mouseClickY = g_windowHeight - y - 1;
}


static void mouse(const int button, const int state, const int x, const int y) {
  g_mouseClickX = x;
  g_mouseClickY = g_windowHeight - y - 1;  // conversion from GLUT window-coordinate-system to OpenGL window-coordinate-system

  g_mouseLClickButton |= (button == GLUT_LEFT_BUTTON && state == GLUT_DOWN);
  g_mouseRClickButton |= (button == GLUT_RIGHT_BUTTON && state == GLUT_DOWN);
  g_mouseMClickButton |= (button == GLUT_MIDDLE_BUTTON && state == GLUT_DOWN);

  g_mouseLClickButton &= !(button == GLUT_LEFT_BUTTON && state == GLUT_UP);
  g_mouseRClickButton &= !(button == GLUT_RIGHT_BUTTON && state == GLUT_UP);
  g_mouseMClickButton &= !(button == GLUT_MIDDLE_BUTTON && state == GLUT_UP);

  g_mouseClickDown = g_mouseLClickButton || g_mouseRClickButton || g_mouseMClickButton;

  if (button == GLUT_LEFT_BUTTON && state == GLUT_DOWN) {
    g_bot.cycleColor();
    glutPostRedisplay();
  }
}


static void keyboard(const unsigned char key, const int x, const int y) {
  switch (key) {
  case 27:
    exit(0);                                  // ESC
  case 'h':
    cout << " ============== H E L P ==============\n\n"
    << "h\t\thelp menu\n"
    << "s\t\tsave screenshot\n"
    << "f\t\tToggle flat/solid shader\n"
    << "1..7\t\tSelect part: arms, legs, wheels, propeller, doors\n"
    << "q/e\t\tMove selected part\n"
    << "r/a/p/b\t\tTransform: robot, auto, avion, barco\n"
    << "m/x\t\tStart/stop walking or driving\n"
    << "l\t\tGreeting with speech and light\n"
    << "d\t\tShoot with sound and visual effect\n"
    << "k\t\tChange colors\n"
    << "left/right or ,/.\tRotate the transformer\n"
    << "up/down or +/-\t\tMove transformer closer/farther\n"
    << "mouse left\tChange colors\n"
    << "mouse right drag\tMove environment\n" << endl;
    break;
  case 's':
    glFlush();
    writePpmScreenshot(g_windowWidth, g_windowHeight, "out.ppm");
    break;
  case 'f':
    g_activeShader ^= 1;
    break;
  case '1':
    g_bot.selectedPart = PART_LEFT_ARM;
    break;
  case '2':
    g_bot.selectedPart = PART_RIGHT_ARM;
    break;
  case '3':
    g_bot.selectedPart = PART_LEFT_LEG;
    break;
  case '4':
    g_bot.selectedPart = PART_RIGHT_LEG;
    break;
  case '5':
    g_bot.selectedPart = PART_WHEELS;
    break;
  case '6':
    g_bot.selectedPart = PART_PROPELLER;
    break;
  case '7':
    g_bot.selectedPart = PART_DOORS;
    break;
  case '0':
    g_bot.selectedPart = PART_BODY;
    break;
  case 'q':
  case 'Q':
    g_bot.adjustSelected(-8.0);
    break;
  case 'e':
  case 'E':
    g_bot.adjustSelected(8.0);
    break;
  case 'r':
  case 'R':
    g_bot.startTransform(FORM_ROBOT);
    break;
  case 'a':
  case 'A':
    g_bot.startTransform(FORM_CAR);
    break;
  case 'p':
  case 'P':
    g_bot.startTransform(FORM_PLANE);
    break;
  case 'b':
  case 'B':
    g_bot.startTransform(FORM_BOAT);
    break;
  case 'm':
  case 'M':
    g_bot.moving = true;
    break;
  case 'x':
  case 'X':
    g_bot.moving = false;
    break;
  case 'l':
  case 'L':
    g_bot.greeting = true;
    g_bot.greetingT = 0.0;
    cout << "Transformer: Hola, profesor! Sistemas encendidos." << endl;
    cout << '\a' << flush;
    break;
  case 'd':
  case 'D':
    g_bot.firing = true;
    g_bot.firingT = 0.0;
    cout << "Disparo activado: pew!" << endl;
    cout << '\a' << flush;
    break;
  case 'k':
  case 'K':
    g_bot.cycleColor();
    break;
  case ',':
    g_bot.yaw -= 8.0;
    break;
  case '.':
    g_bot.yaw += 8.0;
    break;
  case '+':
  case '=':
    g_bot.worldZ += 0.25;
    break;
  case '-':
  case '_':
    g_bot.worldZ -= 0.25;
    break;
  }
  glutPostRedisplay();
}

static void specialKeyboard(const int key, const int x, const int y) {
  switch (key) {
  case GLUT_KEY_LEFT:
    g_bot.yaw -= 8.0;
    break;
  case GLUT_KEY_RIGHT:
    g_bot.yaw += 8.0;
    break;
  case GLUT_KEY_UP:
    g_bot.worldZ += 0.25;
    break;
  case GLUT_KEY_DOWN:
    g_bot.worldZ -= 0.25;
    break;
  }
  glutPostRedisplay();
}

static void idle() {
#ifdef _WIN32
  while (_kbhit()) {
    const int ch = _getch();
    if (ch != 0 && ch != 224)
      keyboard(static_cast<unsigned char>(ch), 0, 0);
  }
#endif

  const double now = glutGet(GLUT_ELAPSED_TIME) * 0.001;
  if (g_lastFrameTime == 0.0)
    g_lastFrameTime = now;
  const double dt = std::min(0.05, now - g_lastFrameTime);
  g_lastFrameTime = now;
  g_bot.update(dt);
  glutPostRedisplay();
}

static void initGlutState(int argc, char * argv[]) {
  glutInit(&argc, argv);                                  // initialize Glut based on cmd-line args
  glutInitDisplayMode(GLUT_RGBA|GLUT_DOUBLE|GLUT_DEPTH);  //  RGBA pixel channels and double buffering
  glutInitWindowSize(g_windowWidth, g_windowHeight);      // create a window
  glutCreateWindow("Transformer 3D - FreeGLUT/GLEW");     // title the window

  glutDisplayFunc(display);                               // display rendering callback
  glutReshapeFunc(reshape);                               // window reshape callback
  glutMotionFunc(motion);                                 // mouse movement callback
  glutMouseFunc(mouse);                                   // mouse click callback
  glutKeyboardFunc(keyboard);
  glutSpecialFunc(specialKeyboard);
  glutIdleFunc(idle);
}

static void initGLState() {
  glClearColor(128./255., 200./255., 255./255., 0.);
  glClearDepth(0.);
  glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
  glPixelStorei(GL_PACK_ALIGNMENT, 1);
  glCullFace(GL_BACK);
  glEnable(GL_CULL_FACE);
  glEnable(GL_DEPTH_TEST);
  glDepthFunc(GL_GREATER);
  glReadBuffer(GL_BACK);
  if (!g_Gl2Compatible)
    glEnable(GL_FRAMEBUFFER_SRGB);
}

static void initShaders() {
  g_shaderStates.resize(g_numShaders);
  for (int i = 0; i < g_numShaders; ++i) {
    if (g_Gl2Compatible)
      g_shaderStates[i].reset(new ShaderState(g_shaderFilesGl2[i][0], g_shaderFilesGl2[i][1]));
    else
      g_shaderStates[i].reset(new ShaderState(g_shaderFiles[i][0], g_shaderFiles[i][1]));
  }
}

static void initGeometry() {
  initGround();
  initCubes();
  initSphere();
}

int main(int argc, char * argv[]) {
  try {
    initGlutState(argc,argv);

    glewInit(); // load the OpenGL extensions

    cout << (g_Gl2Compatible ? "Will use OpenGL 2.x / GLSL 1.0" : "Will use OpenGL 3.x / GLSL 1.3") << endl;
    if ((!g_Gl2Compatible) && !GLEW_VERSION_3_0)
      throw runtime_error("Error: card/driver does not support OpenGL Shading Language v1.3");
    else if (g_Gl2Compatible && !GLEW_VERSION_2_0)
      throw runtime_error("Error: card/driver does not support OpenGL Shading Language v1.0");

    initGLState();
    initShaders();
    initGeometry();

    glutMainLoop();
    return 0;
  }
  catch (const runtime_error& e) {
    cout << "Exception caught: " << e.what() << endl;
    return -1;
  }
}
