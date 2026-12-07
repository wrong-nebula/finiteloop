# Report 18: `AcademySoftwareFoundation/Imath` 3-Arg `Imath::transform(box, m, result)` Leaves `result` Unmodified (Stale or Empty) for Empty/Infinite Boxes

- **Package & Version:** `AcademySoftwareFoundation/Imath` `main` (`5b39e46`, v3.2.0)
- **Affected File:** `src/Imath/ImathBoxAlgo.h:192–198` (`Imath::transform(const Box<Vec3<S>>& box, const Matrix44<T>& m, Box<Vec3<S>>& result)`)
- **Upstream Status:** **Unreported & unfixed** on `Imath` `main` (held locally — not yet submitted). Live `gh issue list --state all` confirmed zero matching issues for `ImathBoxAlgo`.

## Summary

The 3-argument overload `Imath::transform(box, m, result)` documents:
> *"Transform a 3D box by a matrix, and compute a new box that tightly encloses the transformed box. The transformed box is returned in the `result` argument. ... A transformed empty box is still empty, and a transformed infinite box is still infinite"*

However, line 197 executes:

```cpp
if (box.isEmpty () || box.isInfinite ()) { return; }
```

**without assigning `result = box;`!** Compare the 2-argument overload directly above it at line 116 (`if (box.isEmpty () || box.isInfinite ()) return box;`). As a result:

1. **Infinite box becomes empty:** Passing a default-constructed `Box3f result;` (empty) and an infinite `box` leaves `result` **empty** (`result.isInfinite() == false, result.isEmpty() == true`) — breaking frustum culling / BVH traversal for infinite scene primitives!
2. **Empty box retains stale geometry:** Reusing `result` across objects in a scene graph loop leaves the **previous object's bounding box** in `result` whenever an empty box is transformed!

## Minimal Self-Contained Reproducer

See [repro.cpp](file:///Users/samuelzeller/conductor/comp/apple-neural-compiler/docs/sci_reports/18_imath_box_transform_stale_result/repro.cpp).

### Actual vs. Expected Output (`Imath` `main` `5b39e46`, Clang `-O2 -fsanitize=undefined`)

```text
transform(emptyBox, I, stale_result): isEmpty=0, min=(1.0,2.0,3.0) (expected isEmpty=1!)
transform(infBox, I, default_result): isInfinite=0, isEmpty=1      (expected isInfinite=1!)
2-arg transform(infBox, I):           isInfinite=1, isEmpty=0
```

## Proposed Minimal Patch & Regression Test

Assign `result = box;` before returning (note: check `if (&result != &box) result = box;` or simply `result = box;` — self-assignment of `Box<Vec3<S>>` is trivially safe).

See [fix.patch](file:///Users/samuelzeller/conductor/comp/apple-neural-compiler/docs/sci_reports/18_imath_box_transform_stale_result/fix.patch).
