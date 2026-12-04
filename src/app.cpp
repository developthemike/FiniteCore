#include "app.h"

#include <algorithm>
#include <cmath>
#include <cstdio>

namespace fc {

std::string formatTime(double t, double dt) {
    const int decimals = std::clamp(static_cast<int>(std::ceil(-std::log10(dt) - 1e-9)), 0, 6);
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.*f", decimals, t);
    return buf;
}

View3D initialView(const ProblemDef& p, const Mesh& m) {
    View3D v;
    v.mode = p.view.mode;
    v.axis = p.view.axis;
    v.yaw = p.view.yaw;
    v.pitch = p.view.pitch;
    v.zoom = p.view.zoom;
    const double center[3] = {0.5 * (m.xmin + m.xmax), 0.5 * (m.ymin + m.ymax), 0.5 * (m.zmin + m.zmax)};
    for (int a = 0; a < 3; ++a) v.cut[a] = p.view.cutSet ? p.view.cut[a] : center[a];
    return v;
}

#ifdef FC_HAVE_GLFW

namespace {

void mouseButtonCallback(GLFWwindow* w, int button, int action, int) {
    auto* in = static_cast<WindowInput*>(glfwGetWindowUserPointer(w));
    if (button != GLFW_MOUSE_BUTTON_LEFT) return;
    in->dragging = action == GLFW_PRESS;
    glfwGetCursorPos(w, &in->lastX, &in->lastY);
}

void cursorCallback(GLFWwindow* w, double x, double y) {
    auto* in = static_cast<WindowInput*>(glfwGetWindowUserPointer(w));
    if (!in->dragging) return;
    in->dYaw -= 0.35 * (x - in->lastX);
    in->dPitch -= 0.35 * (y - in->lastY);
    in->lastX = x;
    in->lastY = y;
}

void scrollCallback(GLFWwindow* w, double, double dy) {
    static_cast<WindowInput*>(glfwGetWindowUserPointer(w))->zoomSteps += dy;
}

void keyCallback(GLFWwindow* w, int key, int, int action, int) {
    if (action != GLFW_PRESS && action != GLFW_REPEAT) return;
    auto* in = static_cast<WindowInput*>(glfwGetWindowUserPointer(w));
    switch (key) {
        case GLFW_KEY_SPACE: in->paused = !in->paused; break;
        case GLFW_KEY_R: in->reset = true; break;
        case GLFW_KEY_M: in->toggleMesh = true; break;
        case GLFW_KEY_C: in->colormapStep++; break;
        case GLFW_KEY_F: in->fieldStep++; break;
        case GLFW_KEY_S: in->screenshot = true; break;
        case GLFW_KEY_EQUAL:
        case GLFW_KEY_KP_ADD:
        case GLFW_KEY_RIGHT_BRACKET: in->speed = std::min(in->speed * 2.0, 1024.0); break;
        case GLFW_KEY_MINUS:
        case GLFW_KEY_KP_SUBTRACT:
        case GLFW_KEY_LEFT_BRACKET: in->speed = std::max(in->speed / 2.0, 1.0 / 1024.0); break;
        case GLFW_KEY_V: in->modeStep++; break;
        case GLFW_KEY_X: in->axis = 0; break;
        case GLFW_KEY_Y: in->axis = 1; break;
        case GLFW_KEY_Z: in->axis = 2; break;
        case GLFW_KEY_RIGHT:
        case GLFW_KEY_UP:
        case GLFW_KEY_PAGE_UP: in->cutSteps++; break;
        case GLFW_KEY_LEFT:
        case GLFW_KEY_DOWN:
        case GLFW_KEY_PAGE_DOWN: in->cutSteps--; break;
        case GLFW_KEY_HOME: in->resetView = true; break;
        case GLFW_KEY_ESCAPE:
        case GLFW_KEY_Q: glfwSetWindowShouldClose(w, GLFW_TRUE); break;
        default: break;
    }
}

}  // namespace

GLFWwindow* openWindow(const ProblemDef& p, double plotAspect, VulkanContext::Options& vopt) {
    if (!glfwInit()) {
        std::fprintf(stderr, "note: no display available, running headless\n");
        return nullptr;
    }
    if (!glfwVulkanSupported()) {
        std::fprintf(stderr, "note: GLFW reports no Vulkan presentation support, running headless\n");
        glfwTerminate();
        return nullptr;
    }
    uint32_t count = 0;
    const char** exts = glfwGetRequiredInstanceExtensions(&count);
    for (uint32_t i = 0; i < count; ++i) vopt.instanceExtensions.push_back(exts[i]);
    glfwWindowHint(GLFW_CLIENT_API, GLFW_NO_API);
    const int h = p.view.height;
    const int w = p.view.width > 0 ? p.view.width : static_cast<int>(Renderer::preferredWidth(h, plotAspect));
    GLFWwindow* window = glfwCreateWindow(w, h, ("FiniteCore - " + p.title).c_str(), nullptr, nullptr);
    if (!window) {
        std::fprintf(stderr, "note: could not create a window, running headless\n");
        glfwTerminate();
        vopt.instanceExtensions.clear();
        return nullptr;
    }
    vopt.createSurface = [window](VkInstance inst) {
        VkSurfaceKHR s = VK_NULL_HANDLE;
        VK_CHECK(glfwCreateWindowSurface(inst, window, nullptr, &s));
        return s;
    };
    return window;
}

void closeWindow(GLFWwindow* window) {
    if (!window) return;
    glfwDestroyWindow(window);
    glfwTerminate();
}

void attachInput(GLFWwindow* window, WindowInput* input) {
    glfwSetWindowUserPointer(window, input);
    glfwSetKeyCallback(window, keyCallback);
    glfwSetMouseButtonCallback(window, mouseButtonCallback);
    glfwSetCursorPosCallback(window, cursorCallback);
    glfwSetScrollCallback(window, scrollCallback);
}

void applyNavigation(WindowInput& input, View3D& view, const View3D& configView, const Mesh& mesh) {
    if (mesh.dim != 3) {
        input.dYaw = input.dPitch = input.zoomSteps = 0.0;
        input.modeStep = input.cutSteps = 0;
        input.axis = -1;
        return;
    }
    const double lo[3] = {mesh.xmin, mesh.ymin, mesh.zmin}, hi[3] = {mesh.xmax, mesh.ymax, mesh.zmax};
    view.yaw += input.dYaw;
    view.pitch = std::clamp(view.pitch + input.dPitch, -89.0, 89.0);
    view.zoom = std::clamp(view.zoom * std::pow(1.15, input.zoomSteps), 0.2, 25.0);
    input.dYaw = input.dPitch = input.zoomSteps = 0.0;
    if (input.modeStep) {
        view.mode = (view.mode + input.modeStep) % 4;
        input.modeStep = 0;
    }
    if (input.axis >= 0) {  // choose the cut axis; from the plain surface view switch to a clip
        view.axis = input.axis;
        if (view.mode == View3D::Surface) view.mode = View3D::Clip;
        input.axis = -1;
    }
    if (input.cutSteps) {
        const int a = view.axis;
        view.cut[a] = std::clamp(view.cut[a] + input.cutSteps * (hi[a] - lo[a]) / 40.0, lo[a], hi[a]);
        input.cutSteps = 0;
    }
    if (input.resetView) {
        view = configView;
        input.resetView = false;
    }
}

#endif  // FC_HAVE_GLFW

}  // namespace fc
