// Minimal reproducer for Report 20: GLM slerp(vec3) & closestPointOnLine return NaN
#include <cstdio>
#define GLM_ENABLE_EXPERIMENTAL
#include <glm/glm.hpp>
#include <glm/gtx/rotate_vector.hpp>
#include <glm/gtx/closest_point.hpp>

int main() {
    glm::vec3 s_same = glm::slerp(glm::vec3(1, 0, 0), glm::vec3(1, 0, 0), 0.5f);
    glm::vec3 s_near = glm::slerp(glm::vec3(1, 0, 0), glm::normalize(glm::vec3(1, 1e-5f, 0)), 0.5f);
    glm::vec3 cp_deg = glm::closestPointOnLine(glm::vec3(5, 6, 7), glm::vec3(1, 2, 3), glm::vec3(1, 2, 3));

    printf("slerp((1,0,0), (1,0,0), 0.5)   = (%.6g, %.6g, %.6g)  (expected (1, 0, 0))\n", s_same.x, s_same.y, s_same.z);
    printf("slerp((1,0,0), norm(1,1e-5,0)) = (%.6g, %.6g, %.6g)  (expected ~(1, 5e-6, 0))\n", s_near.x, s_near.y, s_near.z);
    printf("closestPointOnLine(p, a, a)    = (%.6g, %.6g, %.6g)  (expected (1, 2, 3))\n", cp_deg.x, cp_deg.y, cp_deg.z);
    return 0;
}
