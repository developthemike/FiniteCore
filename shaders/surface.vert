#version 450
#extension GL_GOOGLE_include_directive : require
#include "scene.glsl"

// Exterior surface: drawn with an index buffer of boundary triangles, so the
// vertex index is the mesh node index. No vertex buffers needed.
layout(location = 0) out vec3 vWorld;  // drawn (deformed) position: lighting
layout(location = 1) out float vT;
layout(location = 2) out vec3 vRef;    // undeformed position: cuts

void main() {
    uint node = uint(gl_VertexIndex);
    vec3 p = nodePosition(node);
    vRef = p;
    vWorld = p + nodeDisplacement(node);
    vT = T[node];
    gl_Position = S.viewProj * vec4(vWorld, 1.0);
}
