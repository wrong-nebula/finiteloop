# Report 19: `g-truc/glm` `glm::pow(quat, y)` and `glm::sqrt(quat)` Return the Inverse Rotation Whenever `q.w < -cos(0.5)`

- **Package & Version:** `g-truc/glm` `master` (`6f14f47`) — OpenGL / Vulkan C++ 3D graphics math library
- **Affected File:** `glm/ext/quaternion_exponential.inl:52–80` (`glm::pow`, `glm::sqrt`)
- **Upstream Status:** **Unreported & unfixed** on `g-truc/glm` `master` (held locally — not yet submitted). Live `gh issue list --state all` + `gh pr list --state all` confirmed `#346` (closed 11 years ago) was about `acos(y)` vs `acos(x.w)`; zero issues or PRs exist for the `x.w < -cos(0.5)` sign bug.

## Summary

In `glm::pow(qua<T, Q> const& x, T y)` (and therefore `glm::sqrt(x)` which calls `pow(x, 0.5)`), lines 52–69 use `asin` when `abs(x.w / magnitude) > cos_one_over_two<T>()` ($\approx 0.87758$) to avoid `acos` precision loss near $\pm 1$:

```cpp
if(abs(x.w / magnitude) > cos_one_over_two<T>())
{
    ...
    Angle = asin(sqrt(VectorMagnitude) / magnitude);
}
else
{
    Angle = acos(x.w / magnitude);
}
```

**It forgets to reflect `Angle` to $\pi - \text{Angle}$ when `x.w < 0`!** (Compare `glm::angle(qua)` in `glm/ext/quaternion_trigonometric.inl:11`, which explicitly handles `if (x.w < 0)`.)

Consequently, for **every unit quaternion with `q.w < -0.87758`** (any quaternion on the negative hemisphere representing a rotation within $\approx 57.3^\circ$ of identity, which arises routinely from slerp/animation/matrix conversions):

- **`glm::pow(q, 1.0f)` returns `(-q.w, +q.x, +q.y, +q.z) = -conj(q)`** — which is neither `q` nor `-q`, and rotates 3D vectors in the **OPPOSITE direction (the inverse rotation!)**!
- **`glm::pow(q, 2.0f)` returns `conj(q * q)`** — again the **inverse rotation** of `q * q`!
- **`glm::sqrt(q) * glm::sqrt(q)` equals `-conj(q)`** instead of `q`!

## Minimal Self-Contained Reproducer

See [repro.cpp](file:///Users/samuelzeller/conductor/comp/apple-neural-compiler/docs/sci_reports/19_glm_quat_pow_negative_w_inverse/repro.cpp).

### Actual vs. Expected Output (`g-truc/glm` `master` `6f14f47`, Clang `-O2 -fsanitize=undefined`)

```text
q                  = (w=-0.950000, x=0.312250, y=0.000000, z=0.000000)
pow(q, 1.0)        = (w= 0.950000, x=0.312250, y=0.000000, z=0.000000)  [BUG: inverse rotation!]
q * q              = (w= 0.805000, x=-0.593275, y=0.000000, z=0.000000)
pow(q, 2.0)        = (w= 0.805000, x= 0.593275, y=0.000000, z=0.000000)  [BUG: opposite sign!]
sqrt(q)^2          = (w= 0.950000, x= 0.312250, y=0.000000, z=0.000000)  [BUG: -conj(q), not q!]
q * (0,1,0)        = (0.000000, 0.805000, -0.593275)
pow(q,1) * (0,1,0) = (0.000000, 0.805000,  0.593275)                     [Z flipped!]
```

## Proposed Minimal Patch & Regression Test

Add `if (x.w < static_cast<T>(0)) Angle = pi<T>() - Angle;` directly after line 68 (`Angle = asin(...)`). Verified under Clang UBSan: `pow(q, 1) == q`, `pow(q, 2) == q * q`, and `sqrt(q) * sqrt(q) == q` to `< 1e-6` in `float32`.

See [fix.patch](file:///Users/samuelzeller/conductor/comp/apple-neural-compiler/docs/sci_reports/19_glm_quat_pow_negative_w_inverse/fix.patch).
