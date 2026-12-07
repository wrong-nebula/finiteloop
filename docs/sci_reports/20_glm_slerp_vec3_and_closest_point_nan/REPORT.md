# Report 20: `g-truc/glm` `glm::slerp(vec3, vec3, a)` Returns `(NaN, NaN, NaN)` for Identical / Nearly-Parallel Vectors, and `glm::closestPointOnLine(p, a, a)` Returns `NaN`

- **Package & Version:** `g-truc/glm` `master` (`6f14f47`)
- **Affected Files:**
  - `glm/gtx/rotate_vector.inl:6–25` (`glm::slerp(vec<3, T, Q> const& x, vec<3, T, Q> const& y, T const& a)`)
  - `glm/gtx/closest_point.inl:6–44` (`glm::closestPointOnLine`)
- **Upstream Status:** **Unreported & unfixed** on `g-truc/glm` `master` (held locally — not yet submitted). Live `gh issue list --state all` + `gh pr list --state all` confirmed zero matching issues/PRs for `slerp vec3` or `closestPointOnLine`.

## Summary

Two ubiquitous 3D geometry helpers in `glm/gtx/` silently divide by zero and poison 3D scenes/animations with `(NaN, NaN, NaN)` on completely ordinary inputs:

1. **`glm::slerp(vec3, vec3, a)` (`glm/gtx/rotate_vector.inl:6–25`):**
   Computes `Alpha = acos(dot(x, y))`, `SinAlpha = sin(Alpha)`, and divides by `SinAlpha` without clamping `CosAlpha` to `[-1, 1]` or falling back to linear interpolation when `CosAlpha > 1 - epsilon` (unlike `glm::slerp(quat, quat, a)` in `quaternion_common.inl:58`).
   - `glm::slerp(vec3(1, 0, 0), vec3(1, 0, 0), 0.5f)` → **`(nan, nan, nan)`** (expected `(1, 0, 0)`)
   - `glm::slerp(vec3(1, 0, 0), normalize(vec3(1, 1e-5f, 0)), 0.5f)` → **`(nan, nan, nan)`** (expected `(1, 5e-6, 0)`)
2. **`glm::closestPointOnLine(point, a, b)` (`glm/gtx/closest_point.inl:6–44`):**
   Unconditionally divides `(b - a) / distance(a, b)`. When a segment is degenerate (`a == b`), `LineDirection` becomes `(NaN, NaN, NaN)`, `Distance` becomes `NaN`, both clamp checks fail, and it returns **`(nan, nan, nan)`** instead of `a`!

## Minimal Self-Contained Reproducer

See [repro.cpp](file:///Users/samuelzeller/conductor/comp/apple-neural-compiler/docs/sci_reports/20_glm_slerp_vec3_and_closest_point_nan/repro.cpp).

### Actual vs. Expected Output (`g-truc/glm` `master` `6f14f47`, Clang `-O2 -fsanitize=undefined`)

```text
slerp((1,0,0), (1,0,0), 0.5)     = (nan, nan, nan)  (expected (1, 0, 0))
slerp((1,0,0), norm(1,1e-5,0))   = (nan, nan, nan)  (expected ~(1, 5e-6, 0))
closestPointOnLine(p, a, a)      = (nan, nan, nan)  (expected (1, 2, 3))
```

## Proposed Minimal Patch & Regression Test

1. In `glm::slerp(vec3, vec3, a)`: clamp `CosAlpha` to `[-1, 1]`, and when `CosAlpha > 1 - epsilon<T>()` (small angle / identical vectors), fall back to `normalize(mix(x, y, a))` (matching `glm::slerp(qua, qua, a)`).
2. In `glm::closestPointOnLine`: guard `if (LineLength == static_cast<T>(0)) return a;`.

See [fix.patch](file:///Users/samuelzeller/conductor/comp/apple-neural-compiler/docs/sci_reports/20_glm_slerp_vec3_and_closest_point_nan/fix.patch).
