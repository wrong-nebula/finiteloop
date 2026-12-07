// Minimal reproducer for Report 18: Imath::transform(box, m, result) drops empty/infinite box
#include <cstdio>
#include "ImathBoxAlgo.h"

int main() {
    Imath::M44f m; // identity
    Imath::Box3f emptyBox;
    Imath::Box3f infBox;
    infBox.makeInfinite();

    Imath::Box3f stale(Imath::V3f(1, 2, 3), Imath::V3f(4, 5, 6));
    Imath::transform(emptyBox, m, stale);
    printf("transform(emptyBox, I, stale):   isEmpty=%d, min=(%.1f,%.1f,%.1f)  (expected isEmpty=1)\n",
           (int)stale.isEmpty(), stale.min.x, stale.min.y, stale.min.z);

    Imath::Box3f out;
    Imath::transform(infBox, m, out);
    printf("transform(infBox, I, default):   isInfinite=%d, isEmpty=%d          (expected isInfinite=1)\n",
           (int)out.isInfinite(), (int)out.isEmpty());
    return 0;
}
