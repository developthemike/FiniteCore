#pragma once

// Pieces shared by the heat (main.cpp) and elasticity (elastic_app.cpp)
// front ends: command-line options, the live window and its 3D navigation.

#include <string>
#include <vector>

#include "mesh.h"
#include "problem.h"
#include "renderer.h"
#include "vk_context.h"

#ifdef FC_HAVE_GLFW
#define GLFW_INCLUDE_VULKAN
#include <GLFW/glfw3.h>
#endif

namespace fc {

struct Options {
    std::string config;
    std::vector<std::string> overrides;
    bool headless = false;
    int device = -1;
    bool listDevices = false;
    bool compareCpu = false;
    bool exitWhenDone = false;
    bool validation = false;
    bool noOutput = false;
    bool quiet = false;
    bool profile = false;
};

// t with as many decimals as dt needs.
std::string formatTime(double t, double dt);
// 3D camera/cut settings from the config (the cut point defaults to the domain centre).
View3D initialView(const ProblemDef& p, const Mesh& m);

#ifdef FC_HAVE_GLFW
struct WindowInput {
    bool paused = false, reset = false, toggleMesh = false, screenshot = false;
    int colormapStep = 0;
    int fieldStep = 0;  // elasticity: cycle the colour field
    double speed = 1.0;
    // 3D navigation
    bool dragging = false, resetView = false;
    double lastX = 0, lastY = 0, dYaw = 0, dPitch = 0, zoomSteps = 0;
    int modeStep = 0, axis = -1, cutSteps = 0;
};

// Creates the live window titled after the problem, sized for a plot of the
// given aspect, and adds what Vulkan needs to present to it to `vopt`.
// Returns null (after saying why) when no window can be shown.
GLFWwindow* openWindow(const ProblemDef& p, double plotAspect, VulkanContext::Options& vopt);
void closeWindow(GLFWwindow* window);
// Routes keyboard and mouse events of the window into `input`.
void attachInput(GLFWwindow* window, WindowInput* input);
// Applies (and consumes) the pending rotate / zoom / cut events to the 3D view.
void applyNavigation(WindowInput& input, View3D& view, const View3D& configView, const Mesh& mesh);
#endif

// The static elasticity front end (physics = elasticity).
int runElasticity(const Options& opt, const ProblemDef& prob, const Mesh& mesh);
// The antenna front ends (physics = antenna), for rotationally symmetric antennas
// and for Yagis; they build their own meshes.
int runAntenna(const Options& opt, const ProblemDef& prob);
int runYagi(const Options& opt, const ProblemDef& prob);

}  // namespace fc
