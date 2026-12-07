// Minimal reproducer for Report 17: Imath::solveCubic NaN/Inf on x^3 + d = 0 (d > 0)
#include <cstdio>
#include <cmath>
#include "ImathRoots.h"

int main() {
    double roots[3] = {0, 0, 0};
    int n1 = Imath::solveCubic(1.0, 0.0, 0.0, 1.0, roots);
    printf("solveCubic(1, 0, 0, 1)     -> n=%d, x[0]=%.17g  (expected -1.0)\n", n1, roots[0]);

    int n2 = Imath::solveCubic(1.0, 0.0, 0.0, 8.0, roots);
    printf("solveCubic(1, 0, 0, 8)     -> n=%d, x[0]=%.17g  (expected -2.0)\n", n2, roots[0]);

    int n3 = Imath::solveCubic(1.0, 0.0, 1e-10, 1.0, roots);
    printf("solveCubic(1, 0, 1e-10, 1) -> n=%d, x[0]=%.17g  (expected -1.0000000000333333)\n", n3, roots[0]);
    return 0;
}
