#version 450
#extension GL_GOOGLE_include_directive : require
#include "scene.glsl"

layout(location = 0) in vec3 inPos;
layout(location = 0) out vec3 vWorld;  // undeformed position (for the cut tests)

void main() {
    vWorld = inPos;
    vec3 p = draw.deform != 0 ? inPos + nodeDisplacement(uint(gl_VertexIndex)) : inPos;
    gl_Position = S.viewProj * vec4(p, 1.0);
    // Pull lines slightly towards the camera so they win against the faces
    // they lie on.
    gl_Position.z -= 2e-4 * gl_Position.w;
}
