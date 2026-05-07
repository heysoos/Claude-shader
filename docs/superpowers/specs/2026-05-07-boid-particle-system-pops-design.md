# Boid-like Particle System with POPs — Design

**Date:** 2026-05-07
**Project:** `C:\Users\Heysoos\Documents\TD Projects\Claude-shader`
**Status:** Spec — pending user review

---

## Goal

Build a 2D, GPU-resident, boid-like particle system inside TouchDesigner using the POP family. Initial scope is the **physics core** of the existing reference compute shader (`.claude/reference_particle_shader_audioin.glsl`), single-species, single-attractor — without the multi-species Jij matrix, audio reactivity, or per-particle mass/charge LUT (those are explicit Phase 2).

Target scale: **~100,000 particles at interactive framerate** on a single modern GPU.

The deliverable is a complete, runnable scene with: particle simulation, particle rendering, a draggable glassmorphism control panel composited into the render, and live parameter binding.

## Non-goals (Phase 2 / deferred)

- Multi-species interaction matrix (`Jij[self_color][other_color]`)
- Per-species mass and charge lookup
- Audio-reactive parameters
- 3D extension
- "Strong/weak force" experimental terms in the reference shader

## Physics scope (Phase 1)

Ported directly from `reference_particle_shader_audioin.glsl`, simplified to single species:

| Term | Formula | Notes |
|---|---|---|
| Attraction | `G · 1/r²` toward neighbor | Within `radius_long`, gated by vision cone |
| Alignment | `A · (v_other − v_self)` | Within `radius_long`, gated by vision cone |
| Repulsion | `C · 1/r²` away from neighbor | Within `radius_short` (smaller); no vision-cone gate |
| Vision cone | `dot(normalize(v_self), normalize(diff)) > vision_cos` | Threshold parameter |
| Drag | `−F · v · |v|` (quadratic) | Provided by `particlePOP` damping/PartDrag where possible; supplemented in shader if needed |
| Velocity clip | `|v| ≤ v_max` | Hard clip per frame |
| Mouse attractor | Radial pull toward `m_in.xy` within `m_in.w`, strength `m_in.z` | Optional, toggleable |
| Boundaries | Periodic wraparound on `[−bounds.x/2, bounds.x/2]` × `[−bounds.y/2, bounds.y/2]` | Distance calc is also periodic (toroidal) |

## Architecture

### Top-level pipeline

```
   /params (baseCOMP, custom params)  ←─── bound by both sim and UI
        │
        ├──→  /sim (boid POP chain)          ──→  popsToInstancesTOP  ──→  /render (geoCOMP + renderTOP)  ──┐
        │                                                                                                   │
        └──→  /ui (panel COMP, draggable)    ──────────────────────────────→  panelTOP                      │
                                                                                  │                         │
                                                                                  ↓                         │
                                                                          /composite (overTOP)  ←───────────┘
                                                                                  │
                                                                                  ↓
                                                                              perform / output TOP
```

Three subsystems: **sim** (this spec's physics chain), **render** (particle visualization), **ui** (control panel). All share a single `/params` source-of-truth COMP.

### Sim chain (one frame)

```
particlePOP ────────────────────────────────────── (Target Particles Update POP = 'null_out')
     │  Reads PartForce from feedback.
     │  Integrates: V += (F/m)·dt;  P += V·dt
     │  Applies: PartDrag, Velocity Damping
     ↓
mathPOP_wrap                                       — periodic boundary on P.xy (modulo into [−bounds/2, bounds/2])
     ↓
neighborPOP                                        — Output mode: "Neighbors"
     │  Spatial query on P (GPU). Writes:
     │     Nebr[]      (uint indices, sentinel 4294967295 for empty slots)
     │     NumNebrs    (actual count)
     │  Configured with max_neighbors K and search radius R
     ↓
glsladvancedPOP_force_kernel                       — single-dispatch compute shader
     │  Per particle:
     │     for i in 0..NumNebrs:
     │         j = Nebr[i]
     │         diff = periodic(P[j] − P_self)
     │         r = length(diff)
     │         if r < radius_short:
     │             accum -= C · diff/r³               (repulsion)
     │         if r < radius_long  &&  dot(v_self_dir, diff/r) > vision_cos:
     │             accum += G · diff/r³               (attraction; symmetric mass = 1)
     │             accum += A · (V[j] − V_self)       (alignment)
     │  Write accum into PartForce
     ↓
forceradialPOP_mouse                               — adds mouse attractor to PartForce
     │  Position from CHOP (mouseinCHOP)
     │  Magnitude/radius parameters
     ↓
limitPOP_vel  (optional)                           — hard clip PartVel to v_max
     │  May be redundant if particlePOP damping suffices; verify during impl.
     ↓
nullPOP_out                                        — Target referenced by particlePOP
```

### Choice of operators (rationale)

- **`particlePOP`** owns integration & feedback (canonical TD pattern). We avoid hand-rolling V += F·dt.
- **`neighborPOP`** does the spatial acceleration on GPU. This is the load-bearing performance choice — without it, 100k particles is infeasible.
- **`glsladvancedPOP`** (single shader dispatch mode) hosts the inner force kernel. Reads `Nebr` index attribute from `neighborPOP`, reads `P` and `PartVel` for self and neighbors, writes `PartForce`. Does NOT do integration or boundary wrap.
- **`forceradialPOP`** is a native composable force; clean for mouse/external attractor.
- **`mathPOP`** for periodic wrap on `P.xy`. Simple per-component modulo — no shader needed.

### Why a custom shader at all?

The vision-cone gate (`dot(v_self_dir, diff_dir) > vision_cos`) cannot be expressed by `neighborPOP`'s built-in average/IDW outputs because the gate is direction-of-travel-dependent, not distance-dependent. Once we're writing a kernel for that, it's natural to compute attraction and alignment in the same pass instead of stacking three separate `neighborPOP` instances with different radii.

## Components

### 1. `particlePOP` (integrator)
- `Source`: pointgenerator-style random seed — N particles
- `Target Particles Update POP`: `'null_out'` (relative path)
- `Time Integration`: enabled
- `Velocity Damping`: tuned to match reference's friction roughly (start ~0.02)
- Initial velocity attribute: small random `PartVel` per particle (matches reference's `rand_vel`)

### 2. `mathPOP_wrap`
- Operates on `P` attribute, x and y components
- Formula: `(p + bounds/2) mod bounds − bounds/2`
- Z left untouched (we're 2D; could pin to 0)

### 3. `neighborPOP`
- Search attribute: `P`
- Output mode: `Neighbors` (we want indices, not pre-averaged)
- Max neighbors `K`: start at 32 (tunable; higher = more accurate but more shader work)
- Max search radius: `radius_long` (re-used as the outer bound; finer gating happens in shader)
- Optional: also output distance attribute for cheap reuse

### 4. `glsladvancedPOP_force_kernel`
- Mode: single shader dispatch
- Reads:
  - `P` (position, vec3)
  - `PartVel` (velocity, vec3)
  - `Nebr` (uint array per point)
  - `NumNebrs` (uint per point)
- Writes:
  - `PartForce` (vec3, += into existing if present)
- Uniforms: `G`, `A`, `C`, `radius_long`, `radius_short`, `vision_cos`, `bounds` (vec2)
- Skeleton (~40 lines):

```glsl
layout(...) in;
uniform float G, A, C;
uniform float radius_long, radius_short;
uniform float vision_cos;
uniform vec2  bounds;

vec2 periodic_diff(vec2 d) {
    return d - round(d / bounds) * bounds;
}

void main() {
    uint i = gl_GlobalInvocationID.x;
    if (i >= numPoints) return;

    vec2 P_self = P[i].xy;
    vec2 V_self = PartVel[i].xy;
    vec2 V_dir  = length(V_self) > 1e-6 ? normalize(V_self) : vec2(0.);

    vec2 force = vec2(0.);
    uint n = NumNebrs[i];
    for (uint k = 0u; k < n; ++k) {
        uint j = Nebr[i * MAX_NEBRS + k];
        if (j == 0xFFFFFFFFu || j == i) continue;

        vec2 diff = periodic_diff(P[j].xy - P_self);
        float r2  = dot(diff, diff);
        float r   = sqrt(r2 + 1e-6);
        vec2 dir  = diff / r;

        if (r < radius_short) {
            force -= C * dir / r2;                  // repulsion
        }
        if (r < radius_long && dot(V_dir, dir) > vision_cos) {
            force += G * dir / r2;                  // attraction
            force += A * (PartVel[j].xy - V_self);  // alignment
        }
    }

    PartForce[i].xy += force;
}
```

(Exact attribute access syntax for SSBO/attribute arrays in `glsladvancedPOP` to be verified during implementation — Context7 confirmed read/write of attributes is supported but didn't surface the exact binding syntax.)

### 5. `forceradialPOP_mouse`
- Position parameter driven by a `mouseinCHOP` (or constant CHOP for testing)
- Strength + radius exposed as project-level parameters

### 6. `limitPOP_vel`
- Clip `PartVel` magnitude to `v_max`
- May be removable if `particlePOP` velocity-damping handles it sufficiently

### 7. `nullPOP_out`
- Pure pass-through, only purpose is to be the named target of `particlePOP`'s feedback

## Render

Particles are rendered as instanced point sprites with velocity-direction color and additive blending — a standard "glowing flock" look that scales to 100k cleanly.

### Pipeline

```
/sim/null_out (POP)
    ↓
poptoTOP                          — POP attributes (P, PartVel) → texture(s)
    ↓                               One row per particle, channels = attribute components.
geoCOMP_particles                 — instancing source = the poptoTOP textures
    │ Instance count = N
    │ Instance translate = P.xy from texture
    │ Instance custom attr = PartVel.xy from texture (used by material for color)
    │ Geometry = single point or tiny quad (rectangleSOP, 2px-equivalent in world units)
    ↓
glslMAT_particles                 — point-sprite material:
    │ - vertex shader: pass through instance position
    │ - fragment shader: color = HSV(angle = atan2(vy,vx), s=1, v=1) → RGB,
    │                    alpha = soft circular mask (1 - smoothstep at edges)
    │ - blending: additive (one, one)
    ↓
camera_ortho                      — orthographic, framed to bounds + small margin
    ↓
renderTOP_particles               — float16 format (HDR for bloom)
    ↓
bloom (blurTOP + addTOP)          — downsample, blur, add back. Optional but cheap and dramatic.
    ↓
levelTOP_tonemap                  — clamp/curve to display range
    ↓
null_render_out                   — the "scene" the UI gets composited over
```

### Choices & rationale

- **Velocity-direction hue** — visually exposes alignment behavior; clusters of same-color particles = aligned subflock. Free debugging signal.
- **Additive blending** — multiple particles overlapping = brighter; gives natural "density glow" without explicit density estimation.
- **Float16 render target** — needed so additive HDR > 1.0 doesn't clip before bloom.
- **Bloom is optional** — first iteration without it; add in tuning pass if the look is flat.
- **Single point/tiny quad geometry** — at 100k, anything more complex than a couple-vertex sprite tanks framerate. Point-sprite via material handles the disc shape in fragment.

### Open verification points

- Whether instancing pulls from `poptoTOP` directly or needs an intermediate `pointtransformTOP` / explicit attribute setup. Both work; first iteration uses whichever the operator's docs surface as the canonical pattern.
- `pointspriteMAT` (a built-in MAT) is an alternative to a custom `glslMAT` and may handle the point-sprite math for free. Try it first; fall back to custom GLSL only if we need per-particle color from velocity.

## Control Panel UI

A floating, draggable, glassmorphism control panel composited into the render. Single source of truth for parameters: `/params` baseCOMP. The panel binds to it, and so does the sim.

### Visual specification

- **Surface**: dark translucent fill (`rgba ≈ 0.06, 0.07, 0.09, 0.55`) over a real backdrop blur of the render behind the panel
- **Stroke**: 1px hairline, accent color (`rgba ≈ 0.45, 0.85, 1.0, 0.35`), inner-stroke style
- **Corner radius**: 12px
- **Drop shadow**: subtle, dark, ~24px blur, low alpha — implies floating above the render
- **Typography**: monospace (Inter Mono, JetBrains Mono, or TD's default mono). All-lowercase or sentence-case, never uppercase. 11–13px.
- **Drag handle**: top bar of panel, 28px tall, thin centered grip indicator (3 short horizontal lines)
- **Section dividers**: hairline strokes between groups (Forces / Geometry / Mouse / Render)
- **Sliders**: thin track (2px), filled portion in accent color, draggable thumb (8px circle), value displayed numerically to the right
- **Toggles**: small pill switches with accent color when on

The aesthetic target: feels like a tool from a 2020s generative-art studio, not TD's stock UI.

### Network

```
/ui/panel  (containerCOMP)
    │ Custom params on this COMP define position (Tx, Ty) and visibility (Visible bool).
    │ Drag handle = panelExecuteDAT on top bar that updates Tx, Ty from mouse drag deltas.
    │
    ├── bg_blur_cutout   (compositeTOP)
    │     - input A: blurred render-behind-panel
    │     - input B: dark translucent fill
    │     - mask: panel-shape rounded rect alpha
    │
    ├── stroke_overlay   (rampTOP/edgeTOP) — hairline rounded rect
    │
    ├── header           (containerCOMP, fixed-height drag bar)
    │     - small grip-indicator widget
    │     - close button (toggles /ui/panel.par.Visible)
    │
    └── controls         (layoutCOMP, vertical stack)
          ├── section "Forces"
          │     - sliderCOMP_styled bound to /params.par.G
          │     - sliderCOMP_styled bound to /params.par.A
          │     - sliderCOMP_styled bound to /params.par.C
          │     - sliderCOMP_styled bound to /params.par.Visioncos
          ├── section "Geometry"
          │     - sliderCOMP for Radlong, Radshort, Maxneighbors
          │     - sliderCOMP for Boundsx, Boundsy
          ├── section "Mouse"
          │     - toggle bound to /params.par.Mouseenabled
          │     - sliders for Mousestrength, Mouseradius
          └── section "Render"
                - toggle bound to bloom on/off
                - slider bound to particle size
```

`sliderCOMP_styled` is a custom slider componentized once (a baseCOMP with our visual spec applied) and reused. We do NOT use TD's stock sliderCOMP visuals — they don't match the aesthetic.

### Backdrop blur

The "real glass" effect requires sampling the render *behind* the panel, blurring it, and using that as the panel background. Approach:

1. `cropTOP` the `null_render_out` to the panel's bounding box (panel x,y,w,h drives crop params via expressions on `/params`)
2. `blurTOP` (gaussian, ~16px)
3. Use as input A to the panel's `bg_blur_cutout` compositeTOP, masked by the panel's rounded-rect alpha

Cost: cropping first means we only blur the panel's pixels, not the full frame — cheap.

### Compositing into the render

```
null_render_out  ───┐
                    ↓
                  overTOP_final  ←── panelTOP (renders /ui/panel as a TOP)
                    ↓
                 perform / out_final
```

`panelTOP` is a built-in TOP that renders a Panel COMP. The drag interaction stays live: panel COMPs receive their own mouse events via `panelExecuteDAT` even when displayed via `panelTOP`, as long as the perform window is the input source.

### Drag behavior

- Mouse-down on header → record `(mouse_xy, panel_xy)` snapshot
- Mouse-drag → set panel.par.Tx/Ty = snapshot.panel + (mouse_now - snapshot.mouse)
- Mouse-up → release
- Implemented via `panelExecuteDAT` on the header subcomponent

### Hotkey

- `H` toggles `/ui/panel.par.Visible` (via a `keyboardinDAT`)

## Parameters (UI surface)

All parameters live as **custom parameters on `/params` (a `baseCOMP`)** — single source of truth. The sim chain reads them via expressions (`op('/params').par.G`, etc.). The control panel's sliders and toggles **bind** to them (TD parameter binding), so adjusting either the panel or the parameter dialog updates everything.

| Param | Range | Default | Notes |
|---|---|---|---|
| `Numparticles` | 1k–500k | 100k | Set on `particlePOP` |
| `G` | 0–10 | 1.0 | Attraction strength |
| `A` | 0–5 | 0.5 | Alignment strength |
| `C` | 0–10 | 1.0 | Repulsion strength |
| `Radlong` | 0–5 | 1.0 | Outer interaction radius |
| `Radshort` | 0–2 | 0.3 | Repulsion radius |
| `Visioncos` | −1 to 1 | 0.0 | Cone-of-vision dot threshold (0 = 180° FOV, 1 = 0° FOV) |
| `Maxneighbors` | 4–128 | 32 | K for `neighborPOP` |
| `Vmax` | 1–50 | 10 | Velocity clip |
| `Damping` | 0–1 | 0.02 | `particlePOP` velocity damping |
| `Boundsx`, `Boundsy` | — | 10, 10 | Periodic-boundary box |
| `Mouseenabled` | bool | true | Toggle mouse force |
| `Mousestrength` | −10 to 10 | 1.0 | Sign flips attract/repel |
| `Mouseradius` | 0–10 | 2.0 | |

## Performance plan

The risk is the `neighborPOP` → `glsladvancedPOP` cost at 100k+. Order-of-cost:
- `neighborPOP`: O(N) with a uniform grid; should handle 100k in ms range on modern GPU
- `glsladvancedPOP` kernel: O(N · K) = 100k · 32 = 3.2M iterations/frame, with simple math per iteration — well within budget at 60 fps

**If `neighborPOP` underperforms** (e.g., it's CPU or scales poorly past 50k), fallback options in priority order:
1. Reduce K (max neighbors) — biggest lever, smallest code change
2. Reduce N to whatever runs at 60fps — still useful for development
3. Hand-rolled spatial hash via TOP textures (uniform grid bucketing) feeding into `glsladvancedPOP` — well-understood pattern, but ~150 extra lines and a separate render-target setup
4. Accept brute-force inside `glsladvancedPOP` (your reference shader's pattern), drop `neighborPOP` — works at lower N, doesn't scale to 100k

We commit to fallback #3 only if measurement shows `neighborPOP` is the bottleneck; we will not preemptively build it.

## Testing & validation

No automated test framework for TD networks — validation is visual and via runtime metrics.

**Acceptance signals (in order):**
1. Network builds without errors (`op.TDAPI.CheckErrors`)
2. Simulation runs at target FPS with N=10k (sanity)
3. Visual flocking behavior emerges: particles cluster, align velocities, avoid collisions
4. Vision-cone gate is observable: when `vision_cos` → 1 (narrow FOV), behavior collapses to weakly-coupled
5. Mouse force visibly perturbs the flock
6. Periodic boundaries: a particle leaving the right edge appears on the left without visible pop
7. Scale to N=100k still runs at interactive rate (>30fps acceptable; >60fps target)
8. Particles render as additive sprites with velocity-direction color; flock structure visible at distance
9. Control panel composites over the render with backdrop blur visible
10. Dragging the panel header moves it smoothly; sliders update sim parameters live
11. Hotkey `H` toggles panel visibility without disrupting the sim

## Open questions / risks

1. **`neighborPOP` perf at 100k** — primary risk; covered by fallback plan above.
2. **`glsladvancedPOP` attribute binding syntax** — Context7 confirms it works on point/vert/prim attributes but didn't surface exact GLSL syntax for reading the `Nebr` array. Will resolve during impl by inspecting the operator's auto-generated boilerplate.
3. **Drag formulation mismatch** — reference uses quadratic `−F·v·|v|`; `particlePOP`'s built-in damping is likely linear (`v *= (1−d)`). If the visual feel diverges from the reference, we either (a) accept the linear damping, (b) compute quadratic drag explicitly inside the force kernel and disable particlePOP damping. Decide during tuning, not now.
4. **POP-instancing source for render** — whether `geoCOMP` instancing reads `poptoTOP` directly or needs `pointtransformTOP` / specific attribute names. To verify in implementation; both approaches are documented and the choice doesn't affect the spec.
5. **`panelTOP` mouse routing** — confirm a Panel COMP rendered via `panelTOP` still receives its own `panelExecuteDAT` mouse events when the perform window is the input. If not, fall back to a `mouseinCHOP`-driven manual hit-test (more code but always works).
6. **Backdrop blur cost** — at panel size ~400×600 with a 16px gaussian, this is sub-millisecond on modern GPU; should not measurably affect framerate but worth confirming during perf check.

## Phase 2 (out of scope here, captured for context)

- Multi-species: per-particle "color" attribute → 2D LUT TOP `Jij[self_color][other_color]` sampled in shader, modulating G/A/C
- Per-species mass/charge from a 1D LUT TOP
- Audio: drive `G`, `A`, `radius_long` from `audiospectrumCHOP` bands
- Strong/weak nuclear-force-style terms (line 110-114 of reference, currently commented)
- 3D extension (likely re-enable z component throughout; mostly mechanical)
- UI: presets (save/load slider configurations), color theme switcher, FPS/perf display in panel

## Next step

After user approval of this spec, invoke the `writing-plans` skill to produce a step-by-step implementation plan.
