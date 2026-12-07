// Minimal reproducer for Report 19: GLM glm::pow(quat, y) returns inverse rotation for q.w < -cos(0.5)
#include <cstdio>
#include <cmath>
#include <glm/glm.hpp>
#include <glm/gtc/quaternion.hpp>
#include <glm/ext/quaternion_exponential.hpp>

int main() {
    glm::quat q(-0.95f, std::sqrt(1.0f - 0.95f * 0.95f), 0.0f, 0.0f);
    glm::quat q1 = glm::pow(q, 1.0f);
    glm::quat q2_pow = glm::pow(q, 2.0f);
    glm::quat q2_mul = q * q;
    glm::quat qs = glm::sqrt(q);
    glm::quat qs_sq = qs * qs;

    printf("q            = (w=%.6f, x=%.6f, y=%.6f, z=%.6f)\n", q.w, q.x, q.y, q.z);
    printf("pow(q, 1.0)  = (w=%.6f, x=%.6f, y=%.6f, z=%.6f)\n", q1.w, q1.x, q1.y, q1.z);
    printf("q * q        = (w=%.6f, x=%.6f, y=%.6f, z=%.6f)\n", q2_mul.w, q2_mul.x, q2_mul.y, q2_mul.z);
    printf("pow(q, 2.0)  = (w=%.6f, x=%.6f, y=%.6f, z=%.6f)\n", q2_pow.w, q2_pow.x, q2_pow.y, q2_pow.z);
    printf("sqrt(q)^2    = (w=%.6f, x=%.6f, y=%.6f, z=%.6f)\n", qs_sq.w, qs_sq.x, qs_sq.y, qs_sq.z);

    glm::vec3 v(0.0f, 1.0f, 0.0f);
    glm::vec3 rv_q = q * v;
    glm::vec3 rv_q1 = q1 * v;
    printf("q * (0,1,0)        = (%.6f, %.6f, %.6f)\n", rv_q.x, rv_q.y, rv_q.z);
    printf("pow(q,1) * (0,1,0) = (%.6f, %.6f, %.6f)\n", rv_q1.x, rv_q1.y, rv_q1.z);
    return 0;
}
