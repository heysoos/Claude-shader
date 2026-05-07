# CLAUDE.md

Notes for future Claude Code agents picking up this project. Read this before touching anything.

## How to work in this project

**You operate this project via MCP.** The `mcp__plugin_touchdesigner_touchdesigner__td_execute` tool runs Python inside TD; that's the primary lever. Avoid Bash for anything TD-side.

**Before any MCP call, confirm the TD-side server is up.** `op('TouchDesignerAPI')` must exist inside `/project1` AND its internal `webserver1` DAT must have `Active = On`. If the user reports "fetch failed", the webserver isn't active — they need to flip the toggle. Don't try to fix this from your side; it's a TD UI action.

**Save discipline.** This is not a git repo with auto-commit; the `Main.toe` file only saves on Ctrl+S. After any meaningful change, remind the user to save. The `.toe` format is binary and crash-prone; lost work hurts.

## Architecture cheat sheet

```
/project1/boids/
    /params      baseCOMP — custom params (see below)
    /sim         POP chain
    /render      rendering chain (TOPs + geo + material + bloom + trail)
    /ui          control panel + glass background TOPs
    /composite   final overlay
```

**Sim chain order** (must be preserved when refactoring):
```
seed (pointgeneratorPOP)
  → init_attrs (attributePOP — adds PartVel, PartForce zeros)
  → fb (feedbackPOP, targetpop = '/project1/boids/sim/null_out')
  → nebrs (neighborPOP — populates Nebr[K] indices, NumNebrs)
  → force_kernel (glsladvancedPOP — writes PartForce additively)
  → mouse_force (forceradialPOP — adds to PartForce)
  → integrate (glsladvancedPOP — V += F*dt; P += V*dt; clears PartForce)
  → wrap (glslPOP — periodic wrap or bounce reflect)
  → null_out (nullPOP, the feedback target)
```

The legacy `particles` (particlePOP) is **bypassed** but kept in the network for revertability. Don't delete it without asking.

**Render chain:**
```
sim/null_out
  → pos_top, vel_top (poptoTOP, rgba32float — DO NOT downgrade format, see Gotchas)
  → geo (geometryCOMP, instancing source = pos_top via instancetop, RGB → tx/ty/tz)
  → sprite_mat (glslMAT — additive blend, point-sprite alpha, white)
  → cam (orthographic, orthowidth = Boundsx * 1.1, tz = 5)
  → render_main (renderTOP, rgba16float)
  → trail chain (feedbackTOP + decay + add — gated by Trailenabled)
  → bloom chain (blur + add — gated by Bloomenabled)
  → tonemap → null_render_out
```

**UI is a containerCOMP at `/project1/boids/ui/panel`** with custom Tx/Ty params driving its position, header for drag, body laid out vertically (`align = verttb`) with `sliderCOMP` and `buttonCOMP` widgets bound to `/params` via `ParMode.BIND`. The panel renders into the final composite via `opviewerTOP` (NOT `panelTOP` — that operator name doesn't exist in this TD version).

## Critical gotchas

### Parameter names vary by TD version
Don't trust your training data on TD operator parameter names. Always discover:
```python
print([p.name for p in op('/path').pars()])
print('menu:', op('/path').par.someParam.menuNames)
```
Examples we hit during build: `targetpop` not `targetpopupdate`, `damping` not `velocitydamping`, `nebroutput` not `output`, `instancetop` not `instanceop` (the latter is for CHOP/DAT sources), `instancepop` is the **pivot OP** (NOT the instance source — confusingly named).

### Relative paths in expressions resolve to None
This bit us multiple times. Inside an operator's parameter expression, `op('../../params')` may resolve to None even when the absolute path works. **Always use absolute paths** in expressions:
```python
op.par.foo.expr = "op('/project1/boids/params').par.G"  # works
op.par.foo.expr = "op('../../params').par.G"            # may silently fail
```

### Set parameter `mode` explicitly when clearing expressions
Setting `par.expr = ''` does NOT always switch the param back to constant evaluation; the previous broken expression can still throw on cook. Force-set `par.mode = ParMode.CONSTANT` and then `par.val = ...`.

### `pos_top` / `vel_top` need `format = 'rgba32float'`
Default is `useinput`, which falls back to 8-bit when the operator has no input. 8-bit quantizes positions to ~1/256 of the bounds → visible rendering grid (256 lanes per axis). We've already set them to float32 — don't change this.

### glslPOP vs glsladvancedPOP shader API
- **glslPOP**: read attributes via `TDIn_<Name>()`, no index needed (current point only). Write via `<Name>[id]`. Output attributes set via the `outputattrs` parameter (space-separated). Uniforms declared via the `vec` page; type chosen via `vec0type` (we mostly use `vec4`); names auto-declared in the shader (don't redeclare or you'll get "Redeclaration" errors).
- **glsladvancedPOP**: read via `TDInPoint_<Name>(0, id)` for scalar attribs, or `TDInPoint_<Name>(0, id, k)` for the `k`-th element of an array attribute. Write via `oTDPoint_<Name>[id]`. Output attributes listed in `ptoutputattrs`. `outputaccess` is `writeonly` or `readwrite`. Uniforms: same `vec` page; auto-declared as `vec4` regardless of how you intend to interpret components.
- **glslMAT**: uniforms are NOT auto-declared. You must write `uniform vec4 uName;` yourself in the shader.

### `Nebr` indices are uint, not int
The neighbor sentinel is `0xFFFFFFFFu`. Comparisons with `int` cause GLSL compile errors. Use `uint j = TDInPoint_Nebr(0, id, k);`.

### `incquerypt = True` on neighborPOP includes self
The current `nebrs.par.incquerypt = True`. The shader handles this with `if (j == id) continue;`. Don't change `incquerypt` without auditing that skip.

### `Maxneighbors` truncation produces a cluster-lattice artifact
**Open issue.** `neighborPOP` with `distribution = 'default'` returns the first K candidates from its internal spatial-hash traversal — NOT the K nearest by distance. When the actual neighbor count > K, the truncation is bucket-aligned, which manifests as a visible regular cluster lattice in the render. This is bug-like, not emergent physics.

Verified by:
- Setting K very high (3000) — lattice goes away (no truncation happens).
- Setting K low — lattice returns.
- `numhashbuckets` doesn't visibly affect spacing (so it's not a hash-grid alignment issue).
- `distribution = 'closest'` does sort by distance but kills FPS (~2 fps on the user's setup).

Current workaround: keep `Numparticles * pi * Radlong^2 / Boundsx^2 / Boundsy^2 < Maxneighbors`. The right long-term fix is a custom GPU spatial-hash + true K-nearest in our own GLSL, but that's a separate plan-sized task.

### Force kernel additivity contract
`force_kernel` does `oTDPoint_PartForce[id] = prev + force` where `prev = TDInPoint_PartForce(0, id)`. This is so downstream `forceradialPOP` (or future force POPs) can layer on. The integrator's `oTDPoint_PartForce[id] = vec3(0)` zeros it each frame so accumulation is bounded.

### Numparticles changes require a Reset
The seed POP regenerates points based on `Numparticles`, but the feedback loop holds the previous frame's state. After changing `Numparticles`, hit the **Reset Particles** button on `/params` (or pulse `/project1/boids/sim/fb.par.initializepulse`) to re-seed.

## Parameter conventions

All tunables live on `/project1/boids/params`. Sliders/toggles in the UI panel are bound to these via `ParMode.BIND` + `bindExpr`. Some params have UI sliders, some don't (intentionally — e.g. `Numparticles` doesn't because changing it without reset produces undefined state).

| Name | Type | Range | Notes |
|---|---|---|---|
| `Numparticles` | int | 100–500k | Requires Reset after change |
| `G` | float | 0–10 | Attraction (PL mode) / cohesion (Reynolds mode) |
| `A` | float | 0–5 | Alignment |
| `C` | float | 0–10 | Repulsion (PL) / separation (Reynolds) |
| `Visioncos` | float | -1 to 1 | Cone-of-vision dot threshold; -1 = 360° |
| `Radlong` | float | 0–5 | Long-range interaction radius |
| `Radshort` | float | 0–2 | Short-range repulsion radius |
| `Vmax` | float | 1–50 | Velocity magnitude clip |
| `Damping` | float | 0–1 | NOT YET WIRED to integrator (legacy from particlePOP) |
| `Boundsx`, `Boundsy` | float | 1–50 | Box dimensions, centered at origin |
| `Maxneighbors` | int | 4–1024 | K cap on neighborPOP — see lattice gotcha |
| `Mouseenabled` | toggle | — | Gates mouse_force strength |
| `Mousestrength` | float | -10 to 10 | Sign flips attract/repel |
| `Mouseradius` | float | 0–10 | Falloff radius |
| `Particlesize` | float | 0.001–0.2 | Sprite quad size in world units |
| `Particlealpha` | float | 0–1 | Render opacity |
| `Bloomenabled` | toggle | — | Gates bloom add chain |
| `Trailenabled` | toggle | — | Gates feedback trail chain |
| `Traildecay` | float | 0.5–0.999 | Per-frame trail multiplier |
| `Wallmode` | menu | periodic / bounce | Wrap or reflect at bounds |
| `Forcemode` | menu | particlelife / reynolds | Selects force formulation in kernel |
| `Noise` | float | 0–5 | Brownian per-frame velocity kick |
| `Uivisible` | toggle | — | Toggled by `H` hotkey and × button |
| `Reset` | pulse | — | Re-randomizes seed and re-init feedback |

## When in doubt

- Spec: `docs/superpowers/specs/2026-05-07-boid-particle-system-pops-design.md`
- Implementation plan: `docs/superpowers/plans/2026-05-07-boid-particle-system-pops.md`
- Original physics reference: `.claude/reference_particle_shader_audioin.glsl`

## Things to never do

- **Don't strip comments** from shaders or scripts on a refactor pass. The user has paid for those comments to audit the code. Port them through structural changes; never silently delete.
- **Don't introduce relative paths** in parameter expressions — always absolute.
- **Don't use Git Bash to edit `.toe` files** — they're TD-binary; only TD opens them safely.
- **Don't downgrade `pos_top`/`vel_top` format** below `rgba32float`.
- **Don't enable `distribution = 'closest'` on neighborPOP** without warning the user about the FPS cliff.
- **Don't claim the cluster-lattice artifact is "emergent physics"** without first verifying with the user — we already chased that for an hour and it turned out to be a real implementation issue with `neighborPOP`'s default selection.
