# Boid Particle System with POPs Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a 100k-particle, 2D, GPU-resident boid-like system in TouchDesigner using the POP family, with HDR additive rendering and a draggable glassmorphism control panel composited into the render.

**Architecture:** `particlePOP` owns the integration feedback loop. `neighborPOP` does GPU-accelerated spatial queries; `glsladvancedPOP` runs a tight per-pair force kernel over the K nearest neighbors to compute attraction + alignment + repulsion + cone-of-vision. Render uses `poptoTOP` → instanced `geoCOMP` with a velocity-direction HSV `glslMAT`. UI is a custom-styled `containerCOMP` rendered via `panelTOP` and composited onto the render with a real backdrop blur.

**Tech Stack:** TouchDesigner 2025+ (POPs assumed available), GLSL 4.6 compute shaders, Python via TD MCP (`td_execute`).

---

## Conventions

**Network root:** `/project1`. We build a single container `boids` at the root.

**Working tree:**
```
/project1/boids/
    /params         (baseCOMP — single source of truth for tunables)
    /sim            (containerCOMP — POP simulation chain)
    /render         (containerCOMP — particle rendering)
    /ui             (containerCOMP — control panel)
    /composite      (containerCOMP — final overlay & output)
```

**MCP usage:**
- All operator creation goes through `op.TDAPI.CreateOp` (auto-sets viewer=True, handles docked DATs).
- Verification uses `op.TDAPI.CheckErrors` in a SEPARATE `td_execute` call after the change (TD updates error cache on frame boundary).
- Always cook with `op('/path').cook(force=True)` before checking errors.

**No git:** This project is not a git repo. "Commit" steps are replaced with **"Save"** steps where you save `Main.toe` from the TD UI (Ctrl+S) so progress isn't lost. The plan does not auto-save — the engineer does.

**Reference shader:** `.claude/reference_particle_shader_audioin.glsl` in the project root has the original physics this is ported from. Consult when in doubt about a force formula.

**Error-budget pattern for every task:**
1. Make the change in one `td_execute` call.
2. Cook + `CheckErrors` in a SEPARATE `td_execute` call.
3. Visual confirmation in the perform/network editor.
4. Save (`Ctrl+S` in TD).

---

## Phase 0 — Project Skeleton

### Task 0.1: Containers and `/params`

**Files:**
- Create operator: `/project1/boids` (baseCOMP)
- Create operator: `/project1/boids/params` (baseCOMP) with custom params
- Create operator: `/project1/boids/sim` (containerCOMP)
- Create operator: `/project1/boids/render` (containerCOMP)
- Create operator: `/project1/boids/ui` (containerCOMP)
- Create operator: `/project1/boids/composite` (containerCOMP)

- [ ] **Step 1: Verify the TouchDesignerAPI.tox is loaded in the project**

Run via `td_execute`:

```python
print(hasattr(op, 'TDAPI'))
```

Expected: `True`. If `False`, drag `C:/Users/Heysoos/.claude/plugins/cache/claude-touchdesigner/touchdesigner/0.1.6/toe/TouchDesignerAPI.tox` into `/project1` and re-run.

- [ ] **Step 2: Create the boids root + subsystem containers**

Run via `td_execute`:

```python
root = op('/project1')
boids = op.TDAPI.CreateOp(root, baseCOMP, 'boids', x=0, y=0)
op.TDAPI.CreateOp(boids, baseCOMP, 'params', x=0, y=200)
op.TDAPI.CreateOp(boids, containerCOMP, 'sim', x=200, y=200)
op.TDAPI.CreateOp(boids, containerCOMP, 'render', x=400, y=200)
op.TDAPI.CreateOp(boids, containerCOMP, 'ui', x=600, y=200)
op.TDAPI.CreateOp(boids, containerCOMP, 'composite', x=800, y=200)
print([c.name for c in boids.children])
```

Expected output: `['params', 'sim', 'render', 'ui', 'composite']`

- [ ] **Step 3: Add custom parameters to `/project1/boids/params`**

Run via `td_execute`:

```python
p = op('/project1/boids/params')
page = p.appendCustomPage('Boids')

# Sim — counts
page.appendInt('Numparticles', label='Num Particles')[0].default = 100000
page.appendInt('Numparticles')[0].normMin = 1000
page.appendInt('Numparticles')[0].normMax = 500000

# Sim — forces
for name, default, lo, hi in [
    ('G', 1.0, 0.0, 10.0),
    ('A', 0.5, 0.0, 5.0),
    ('C', 1.0, 0.0, 10.0),
    ('Visioncos', 0.0, -1.0, 1.0),
    ('Radlong', 1.0, 0.0, 5.0),
    ('Radshort', 0.3, 0.0, 2.0),
    ('Vmax', 10.0, 1.0, 50.0),
    ('Damping', 0.02, 0.0, 1.0),
    ('Boundsx', 10.0, 1.0, 50.0),
    ('Boundsy', 10.0, 1.0, 50.0),
]:
    par = page.appendFloat(name, label=name)[0]
    par.default = default
    par.normMin = lo
    par.normMax = hi

# Sim — neighbor cap
nb = page.appendInt('Maxneighbors', label='Max Neighbors')[0]
nb.default = 32
nb.normMin = 4
nb.normMax = 128

# Mouse
page.appendToggle('Mouseenabled', label='Mouse Enabled')[0].default = True
mst = page.appendFloat('Mousestrength', label='Mouse Strength')[0]
mst.default = 1.0; mst.normMin = -10.0; mst.normMax = 10.0
mr = page.appendFloat('Mouseradius', label='Mouse Radius')[0]
mr.default = 2.0; mr.normMin = 0.0; mr.normMax = 10.0

# Render
ps = page.appendFloat('Particlesize', label='Particle Size')[0]
ps.default = 0.02; ps.normMin = 0.001; ps.normMax = 0.2
page.appendToggle('Bloomenabled', label='Bloom Enabled')[0].default = True

# UI
page.appendToggle('Uivisible', label='UI Visible')[0].default = True
print([par.name for par in p.customPars])
```

Expected: a list including `Numparticles`, `G`, `A`, `C`, `Visioncos`, etc.

- [ ] **Step 4: Verify (separate `td_execute` call)**

```python
op('/project1/boids').cook(force=True)
print(op.TDAPI.CheckErrors(op('/project1/boids'), recurse=True))
```

Expected: `No errors found`.

- [ ] **Step 5: Save**

Tell the user: "Save the project (Ctrl+S in TD)."

---

## Phase 1 — Minimal Moving Particles

### Task 1.1: `particlePOP` seeds N points and runs feedback loop

**Files:**
- Create operator: `/project1/boids/sim/particles` (particlePOP)
- Create operator: `/project1/boids/sim/null_out` (nullPOP)

- [ ] **Step 1: Create particlePOP and null output**

```python
sim = op('/project1/boids/sim')
particles = op.TDAPI.CreateOp(sim, particlePOP, 'particles', x=0, y=0)
null_out = op.TDAPI.CreateOp(sim, nullPOP, 'null_out', x=800, y=0)
# Direct connection for now; we'll insert force chain between them in later tasks.
null_out.inputConnectors[0].connect(particles)

# Configure particlePOP
particles.par.numpoints.expr = "op('../params').par.Numparticles"

# Distribute initial points: random in 2D bounding box.
particles.par.distribution = 'volume'  # value to verify per param help
particles.par.shape = 'box'
particles.par.sizex.expr = "op('../params').par.Boundsx"
particles.par.sizey.expr = "op('../params').par.Boundsy"
particles.par.sizez = 0  # 2D

# Close the feedback loop
particles.par.targetpopupdate = 'null_out'  # exact name to verify

# Enable time integration with damping
particles.par.timeintegration = True
particles.par.velocitydamping.expr = "op('../params').par.Damping"

print([p.name for p in particles.pars() if 'distri' in p.name.lower() or 'target' in p.name.lower() or 'velocity' in p.name.lower()])
```

Note: parameter names are educated guesses based on Context7. **If any of `distribution`, `shape`, `sizex/y/z`, `targetpopupdate`, `timeintegration`, `velocitydamping` are wrong**, the print at the end will show the real names — pick the closest match and re-run with corrected names.

- [ ] **Step 2: Verify by checking errors and point count**

```python
op('/project1/boids/sim/particles').cook(force=True)
print(op.TDAPI.CheckErrors(op('/project1/boids/sim'), recurse=True))
print('numPoints =', op('/project1/boids/sim/null_out').numPoints)
```

Expected: no errors, `numPoints = 100000` (or whatever `Numparticles` is set to).

- [ ] **Step 3: Save**

---

### Task 1.2: Quick visual sanity check via poptoCHOP

**Files:**
- Create operator: `/project1/boids/sim/popto_dbg` (poptoCHOP) — temporary, removed in Task 3.1

- [ ] **Step 1: Wire a debug poptoCHOP to inspect a few particle positions**

```python
sim = op('/project1/boids/sim')
dbg = op.TDAPI.CreateOp(sim, poptoCHOP, 'popto_dbg', x=1000, y=0)
dbg.par.pop = 'null_out'
dbg.par.attribs = 'P'
dbg.cook(force=True)
ch = dbg.chan('P(0)') if dbg.chan('P(0)') else dbg.chan('tx')
print('first 5 x positions:', [ch[i] for i in range(5)])
```

Expected: 5 floats roughly within `[-Boundsx/2, Boundsx/2]`. If the values change between successive runs, integration is moving the particles (good).

- [ ] **Step 2: Save**

---

### Task 1.3: Periodic boundary wrap

**Files:**
- Create operator: `/project1/boids/sim/wrap` (mathPOP)

- [ ] **Step 1: Insert mathPOP between particles and null_out**

```python
sim = op('/project1/boids/sim')
particles = op('/project1/boids/sim/particles')
null_out = op('/project1/boids/sim/null_out')

wrap = op.TDAPI.CreateOp(sim, mathPOP, 'wrap', x=400, y=0)
# Disconnect direct line, splice in wrap
null_out.inputConnectors[0].disconnect()
wrap.inputConnectors[0].connect(particles)
null_out.inputConnectors[0].connect(wrap)

# mathPOP — wrap each component into [-bounds/2, bounds/2]
# We use the "modulo" / range-wrap semantics. mathPOP usually has a
# Combine -> Modulo or similar; we want per-component wrap on P.
# If mathPOP supports an Expression mode on attributes:
wrap.par.attrib = 'P'
wrap.par.applytox = True
wrap.par.applytoy = True
wrap.par.applytoz = False

# Operation: post-add bounds/2, modulo bounds, subtract bounds/2.
# Implementation depends on mathPOP capabilities. If a single
# operation can't express it, replace mathPOP with a glslPOP.
print([p.name for p in wrap.pars() if 'oper' in p.name.lower() or 'mode' in p.name.lower()])
```

**Verification of approach:** if `mathPOP` doesn't support range-wrap natively, swap to a `glslPOP` with this compute shader (single-pass per point):

```glsl
// glslPOP_compute, attribute = P
layout (local_size_x = 256) in;
uniform vec2 uBounds;

void main() {
    uint i = gl_GlobalInvocationID.x;
    if (i >= numPoints) return;
    vec3 p = P[i].xyz;
    p.x -= uBounds.x * floor((p.x + uBounds.x*0.5) / uBounds.x);
    p.y -= uBounds.y * floor((p.y + uBounds.y*0.5) / uBounds.y);
    P[i].xyz = p;
}
```

(Exact attribute access syntax inside POP compute shaders is what `glsladvancedPOP_force_kernel` will also need to discover. See Task 2.2 for the discovery procedure.)

- [ ] **Step 2: Verify wrap behavior**

Reduce `Boundsx`/`Boundsy` to small values temporarily (say 2.0) so particles drift to the edges quickly, then watch a single particle's `P[0]` over a few seconds. It should jump from a value near `+Boundsx/2` to `−Boundsx/2` discontinuously — that's the wrap. Reset to 10.0 after.

```python
op('/project1/boids/sim').cook(force=True)
print(op.TDAPI.CheckErrors(op('/project1/boids/sim'), recurse=True))
```

Expected: no errors. Visually, particles stay inside the box.

- [ ] **Step 3: Save**

---

## Phase 2 — Forces & Flocking

### Task 2.1: `neighborPOP` provides Nebr indices

**Files:**
- Create operator: `/project1/boids/sim/nebrs` (neighborPOP)

- [ ] **Step 1: Insert neighborPOP between wrap and null_out**

```python
sim = op('/project1/boids/sim')
wrap = op('/project1/boids/sim/wrap')
null_out = op('/project1/boids/sim/null_out')

nebrs = op.TDAPI.CreateOp(sim, neighborPOP, 'nebrs', x=600, y=0)
null_out.inputConnectors[0].disconnect()
nebrs.inputConnectors[0].connect(wrap)
null_out.inputConnectors[0].connect(nebrs)

nebrs.par.maxneighbors.expr = "op('../params').par.Maxneighbors"
nebrs.par.maxdistance.expr = "op('../params').par.Radlong"
# Output mode = Neighbors (we want raw indices, not averages)
print([p.name for p in nebrs.pars() if 'output' in p.name.lower() or 'mode' in p.name.lower()])
```

Then set the output-mode parameter to the value that means "Neighbors" (raw indices). Per Context7, options are Neighbors / Average / Inverse Distance Weighted Average — exact menu value to discover from the print.

- [ ] **Step 2: Verify Nebr and NumNebrs attributes exist downstream**

```python
n = op('/project1/boids/sim/null_out')
n.cook(force=True)
print('attribs:', list(n.pointAttribs))
```

Expected list contains `Nebr` and `NumNebrs`.

- [ ] **Step 3: Save**

---

### Task 2.2: Discover `glsladvancedPOP` attribute access syntax (research task)

**Files:** none — investigation only.

Goal: find out the exact GLSL syntax this version of TD uses to read/write POP attributes inside a `glsladvancedPOP` compute shader. We do this by creating a throwaway operator and reading its auto-generated boilerplate.

- [ ] **Step 1: Create a throwaway glsladvancedPOP and read its default compute DAT**

```python
sim = op('/project1/boids/sim')
probe = op.TDAPI.CreateOp(sim, glsladvancedPOP, 'probe', x=2000, y=0)
probe_compute = probe.par.computedat.eval()  # Should resolve to probe_compute DAT
print('--- Default boilerplate ---')
print(probe_compute.text)
print('--- Operator info ---')
print(op.TDAPI.GetOperatorInfo('glsladvancedPOP'))
```

Look at the boilerplate for the actual syntax. Likely candidates (in priority order):
1. `P[i].xyz` style buffer-array access (most likely)
2. `point[i].P.xyz` struct-array access
3. `texelFetch(sP, ivec2(i,0), 0).xyz` SSBO-as-texture style

Whichever the boilerplate uses is what we use in Task 2.3. Write the discovered pattern down before continuing — you'll reference it.

- [ ] **Step 2: Inspect the operator's parameter pages for output-attribute config**

```python
print([p.name for p in probe.pars() if 'attrib' in p.name.lower() or 'output' in p.name.lower() or 'thread' in p.name.lower()])
```

This surfaces param names like `Pointoutputattributes`, `Numthreads`, etc. We need to know the exact param names for Task 2.3.

- [ ] **Step 3: Delete the probe**

```python
op('/project1/boids/sim/probe').destroy()
```

- [ ] **Step 4: Note findings**

Record (in your scratch notes for this session):
- Attribute read syntax: ___
- Attribute write syntax: ___
- Output-attributes parameter name: ___
- Thread-count parameter name: ___
- Compute DAT name pattern: `<opname>_compute`

---

### Task 2.3: Force kernel via `glsladvancedPOP`

**Files:**
- Create operator: `/project1/boids/sim/force_kernel` (glsladvancedPOP)
- Modify: `/project1/boids/sim/force_kernel_compute` (auto-created textDAT)

- [ ] **Step 1: Create the operator and configure it**

```python
sim = op('/project1/boids/sim')
nebrs = op('/project1/boids/sim/nebrs')
null_out = op('/project1/boids/sim/null_out')

fk = op.TDAPI.CreateOp(sim, glsladvancedPOP, 'force_kernel', x=800, y=0)
null_out.inputConnectors[0].disconnect()
fk.inputConnectors[0].connect(nebrs)
null_out.inputConnectors[0].connect(fk)

# Set output access to read-write so we can += into PartForce
# (parameter name from Task 2.2 research — likely 'outputaccess')
fk.par.outputaccess = 'readwrite'

# Declare PartForce as an output attribute we will write to.
# (parameter name from Task 2.2 research — likely 'pointoutputattributes')
fk.par.pointoutputattributes = 'PartForce'

# Uniforms: bind to /params
fk.par.vec0name = 'uForces'        # G, A, C, vision_cos
fk.par.vec0valuex.expr = "op('../params').par.G"
fk.par.vec0valuey.expr = "op('../params').par.A"
fk.par.vec0valuez.expr = "op('../params').par.C"
fk.par.vec0valuew.expr = "op('../params').par.Visioncos"

fk.par.vec1name = 'uRadii'         # rad_long, rad_short, max_nebrs (cast), unused
fk.par.vec1valuex.expr = "op('../params').par.Radlong"
fk.par.vec1valuey.expr = "op('../params').par.Radshort"
fk.par.vec1valuez.expr = "op('../params').par.Maxneighbors"

fk.par.vec2name = 'uBounds'        # bounds.x, bounds.y, _, _
fk.par.vec2valuex.expr = "op('../params').par.Boundsx"
fk.par.vec2valuey.expr = "op('../params').par.Boundsy"
print('force_kernel param names:', [p.name for p in fk.pars()])
```

If the uniform parameters use different naming conventions (e.g., `uniform0name` instead of `vec0name`), the print at the end gives you the actual names — adjust and re-run.

- [ ] **Step 2: Write the compute shader**

Open `/project1/boids/sim/force_kernel_compute` and replace its contents with the kernel below. Use whatever attribute access pattern was discovered in Task 2.2; the placeholder pattern below uses `ATTR[i].xyz` style — replace if the discovered pattern differs.

```glsl
// force_kernel_compute
// Computes attraction + alignment + repulsion + cone-of-vision over Nebr indices.

uniform vec4 uForces;   // .x = G, .y = A, .z = C, .w = vision_cos
uniform vec4 uRadii;    // .x = rad_long, .y = rad_short, .z = max_nebrs (float)
uniform vec4 uBounds;   // .x = boundsX,  .y = boundsY

layout (local_size_x = 64) in;

vec2 periodic_diff(vec2 d) {
    return d - vec2(uBounds.x, uBounds.y) * round(d / vec2(uBounds.x, uBounds.y));
}

void main() {
    uint i = gl_GlobalInvocationID.x;
    if (i >= uint(numPoints)) return;

    vec2 P_self = P[i].xy;
    vec2 V_self = PartVel[i].xy;
    float V_len = length(V_self);
    vec2  V_dir = V_len > 1e-6 ? V_self / V_len : vec2(0.);

    vec2  force = vec2(0.);
    uint  n     = NumNebrs[i];
    uint  K     = uint(uRadii.z);

    for (uint k = 0u; k < n && k < K; ++k) {
        // Nebr is an array attribute of size K per point.
        uint j = Nebr[i * K + k];
        if (j == 0xFFFFFFFFu || j == i) continue;

        vec2 diff = periodic_diff(P[j].xy - P_self);
        float r2  = dot(diff, diff) + 1e-6;
        float r   = sqrt(r2);
        vec2  dir = diff / r;

        // Repulsion (close range, no vision-cone gate)
        if (r < uRadii.y) {
            force -= uForces.z * dir / r2;
        }

        // Attraction + alignment (long range, gated by vision cone)
        if (r < uRadii.x && dot(V_dir, dir) > uForces.w) {
            force += uForces.x * dir / r2;
            force += uForces.y * (PartVel[j].xy - V_self);
        }
    }

    // Accumulate into PartForce (read-modify-write because outputaccess = readwrite)
    PartForce[i].xy += force;
}
```

Set the DAT contents:

```python
shader = '''<paste the GLSL above as a Python triple-quoted string>'''
op('/project1/boids/sim/force_kernel_compute').text = shader
op('/project1/boids/sim/force_kernel').cook(force=True)
```

- [ ] **Step 3: Verify it compiled**

```python
print(op('/project1/boids/sim/force_kernel_info').text)
print(op.TDAPI.CheckErrors(op('/project1/boids/sim'), recurse=True))
```

Expected: no compile errors. If you see an error like `'P' is undeclared`, the attribute access syntax from Task 2.2 was wrong — adjust and re-run.

- [ ] **Step 4: Visual verification**

Watch the network for ~10 seconds:
- Particles should now CLUSTER (attraction is working).
- Velocity vectors should ALIGN within clusters (try increasing `A` to 2.0 to make this obvious).
- No two particles should overlap permanently (repulsion is working).
- Reduce `Visioncos` toward 1.0 — flock should disperse (narrow FOV).
- Restore tunable defaults: `G=1, A=0.5, C=1, Visioncos=0`.

- [ ] **Step 5: Save**

---

### Task 2.4: Mouse attractor via `forceradialPOP`

**Files:**
- Create operator: `/project1/boids/sim/mouse` (mouseinCHOP)
- Create operator: `/project1/boids/sim/mouse_force` (forceradialPOP)

- [ ] **Step 1: Create the mouse-input CHOP**

```python
sim = op('/project1/boids/sim')
mouse = op.TDAPI.CreateOp(sim, mouseinCHOP, 'mouse', x=0, y=200)
# Default: outputs tx, ty in [-1, 1] from screen position. Scale to bounds in expressions later.
print([c.name for c in mouse.chans('*')])
```

- [ ] **Step 2: Insert forceradialPOP between force_kernel and null_out**

```python
sim = op('/project1/boids/sim')
fk = op('/project1/boids/sim/force_kernel')
null_out = op('/project1/boids/sim/null_out')

mf = op.TDAPI.CreateOp(sim, forceradialPOP, 'mouse_force', x=1000, y=0)
null_out.inputConnectors[0].disconnect()
mf.inputConnectors[0].connect(fk)
null_out.inputConnectors[0].connect(mf)

# Mouse position in world coordinates: scale [-1,1] by half-bounds.
mf.par.posx.expr = "op('mouse')['tx'] * op('../params').par.Boundsx * 0.5"
mf.par.posy.expr = "op('mouse')['ty'] * op('../params').par.Boundsy * 0.5"
mf.par.posz = 0
mf.par.radius.expr = "op('../params').par.Mouseradius"

# Strength parameter — gate by Mouseenabled
mf.par.strength.expr = "op('../params').par.Mousestrength * (1 if op('../params').par.Mouseenabled else 0)"

print([p.name for p in mf.pars() if 'strength' in p.name.lower() or 'pos' in p.name.lower() or 'radius' in p.name.lower()])
```

Adjust parameter names if the print reveals different names (e.g., `radial`, `force`, `radxyz`).

- [ ] **Step 3: Verify**

```python
op('/project1/boids/sim').cook(force=True)
print(op.TDAPI.CheckErrors(op('/project1/boids/sim'), recurse=True))
```

Expected: no errors. Move the mouse over the network editor — particles should be drawn toward (or pushed from, if Mousestrength is negative) the cursor.

- [ ] **Step 4: Save**

---

## Phase 3 — Render

### Task 3.1: `poptoTOP` exposes positions and velocities as textures

**Files:**
- Create operator: `/project1/boids/render/posVel_top` (poptoTOP)
- Delete operator: `/project1/boids/sim/popto_dbg` (cleanup)

- [ ] **Step 1: Remove debug operator**

```python
op('/project1/boids/sim/popto_dbg').destroy()
```

- [ ] **Step 2: Create poptoTOP that exports P and PartVel**

```python
render = op('/project1/boids/render')
pv = op.TDAPI.CreateOp(render, poptoTOP, 'posVel_top', x=0, y=0)
pv.par.pop = '../sim/null_out'
pv.par.attribs = 'P PartVel'   # space-separated; verify exact format from operator help
pv.cook(force=True)
print('resolution:', pv.width, 'x', pv.height)
print('errors:', op.TDAPI.CheckErrors(op('/project1/boids/render'), recurse=True))
```

Expected: resolution width × height should multiply out to ≥ Numparticles (typical layout is one row per attribute or one pixel per particle — verify in the operator help).

- [ ] **Step 3: Save**

---

### Task 3.2: Geometry COMP with point-instancing on `posVel_top`

**Files:**
- Create operator: `/project1/boids/render/geo` (geometryCOMP)
- Inside it: a `rectangleSOP` (or `circleSOP`) for the sprite quad

- [ ] **Step 1: Create the geometry component and sprite**

```python
render = op('/project1/boids/render')
geo = op.TDAPI.CreateOp(render, geometryCOMP, 'geo', x=200, y=0)

# Inside geo: replace default torus with a small quad
inside = geo
torus = op(geo.path + '/torus1') if op(geo.path + '/torus1') else None
if torus: torus.destroy()
quad = op.TDAPI.CreateOp(geo, rectangleSOP, 'sprite', x=0, y=0)
quad.par.sizex.expr = "op('/project1/boids/params').par.Particlesize"
quad.par.sizey.expr = "op('/project1/boids/params').par.Particlesize"
out = op.TDAPI.CreateOp(geo, outSOP, 'out1', x=200, y=0)
out.inputConnectors[0].connect(quad)
out.display = True
out.render = True
```

- [ ] **Step 2: Configure instancing on the geo COMP**

```python
geo = op('/project1/boids/render/geo')
geo.par.instancing = True
geo.par.instanceop = '../posVel_top'
# Translate channels point to the P channels of posVel_top.
# Exact syntax depends on TD version: TOP-instancing reads pixels by index.
# Likely params: Instance TOP, Instance Translate X/Y/Z = R/G/B
geo.par.instancetop = '../posVel_top'
geo.par.instancetx = 'r'
geo.par.instancety = 'g'
geo.par.instancetz = 'b'
geo.par.instancecount.expr = "op('../../params').par.Numparticles"
print([p.name for p in geo.pars() if 'instan' in p.name.lower()])
```

If parameter names differ (likely they do), adjust based on the print.

- [ ] **Step 3: Verify visually**

Create a temporary `cameraCOMP` and `renderTOP` to check (we'll properly arrange them in 3.3):

```python
render = op('/project1/boids/render')
cam = op.TDAPI.CreateOp(render, cameraCOMP, 'cam', x=400, y=0)
cam.par.projection = 'orthographic'
cam.par.orthowidth.expr = "op('../params').par.Boundsx * 1.1"
cam.par.tz = 5

r = op.TDAPI.CreateOp(render, renderTOP, 'render_dbg', x=600, y=0)
r.par.geometry = 'geo'
r.par.camera = 'cam'
r.par.resolutionw = 1280
r.par.resolutionh = 720
r.cook(force=True)
print(op.TDAPI.CheckErrors(op('/project1/boids/render'), recurse=True))
```

Expected: a render TOP showing white quads scattered over the bounds, moving as the sim runs. If you see one big quad in the middle, instancing isn't pulling translate from the TOP — re-check `instancetx/y/z` channel mapping.

- [ ] **Step 4: Save**

---

### Task 3.3: Velocity-direction HSV material

**Files:**
- Create operator: `/project1/boids/render/sprite_mat` (glslMAT)
- Modify: `/project1/boids/render/sprite_mat_vertex`, `sprite_mat_pixel` (auto-created textDATs)

- [ ] **Step 1: Create the material and assign to the geo's sprite**

```python
render = op('/project1/boids/render')
mat = op.TDAPI.CreateOp(render, glslMAT, 'sprite_mat', x=200, y=200)
op('/project1/boids/render/geo/sprite').par.material = '../sprite_mat'
# Additive blending
mat.par.blendmode = 'add'
# Pass uBounds as uniform (we'll use it nowhere in MAT, but PartVel sampling needs the velocity texture)
mat.par.vec0name = 'uVelTexSize'
# Bind the velocity texture as a sampler. The same poptoTOP holds both P and PartVel.
# We pass it to the MAT as a sampler.
mat.par.sampler0name = 'sPosVel'
mat.par.sampler0op = '../posVel_top'
print([p.name for p in mat.pars() if 'sampler' in p.name.lower() or 'vec' in p.name.lower() or 'blend' in p.name.lower()])
```

- [ ] **Step 2: Vertex shader — pass velocity to fragment**

Set `/project1/boids/render/sprite_mat_vertex` text to:

```glsl
out vec2 vVel;

void main() {
    vec4 worldPos = TDDeform(P);
    gl_Position = TDWorldToProj(worldPos);

    // Read this instance's velocity from the same texture used for instancing.
    int id = TDInstanceID();
    int w  = textureSize(sPosVel, 0).x;
    ivec2 uv = ivec2(id % w, id / w);
    vec4  pv = texelFetch(sPosVel, uv, 0);
    // poptoTOP layout: which channels carry PartVel depends on attribute order.
    // Verify by inspecting posVel_top channel naming in the network editor.
    // Assumption: P in (R,G,B), PartVel in a second row or alpha-packed depending on config.
    vVel = pv.rg;  // PLACEHOLDER — will need adjustment after inspection.
}
```

(Note: this is the load-bearing inspection. If `poptoTOP` outputs separate textures per attribute rather than packing them, we need a second sampler `sVel` bound to a separate `poptoTOP` configured with `attribs = 'PartVel'`. Plan B if needed: create `posOnly_top` and `velOnly_top` as two separate `poptoTOP`s.)

- [ ] **Step 3: Pixel shader — HSV color + soft circular alpha**

Set `/project1/boids/render/sprite_mat_pixel` text to:

```glsl
in vec2 vVel;
out vec4 fragColor;

void main() {
    // Soft circular mask from quad UVs (0..1 across the sprite)
    vec2 uv = vUV.st * 2.0 - 1.0;
    float r = length(uv);
    float alpha = 1.0 - smoothstep(0.7, 1.0, r);
    if (alpha <= 0.0) discard;

    // HSV: hue from velocity direction, full saturation/value
    float ang = atan(vVel.y, vVel.x);            // [-pi, pi]
    float h   = fract(ang / 6.2831853 + 0.5);    // [0, 1]
    vec3  rgb = TDHSVToRGB(vec3(h, 1.0, 1.0));

    fragColor = TDOutputSwizzle(vec4(rgb * alpha, alpha));
}
```

Apply via `td_execute`:

```python
op('/project1/boids/render/sprite_mat_vertex').text = '''<vertex shader from above>'''
op('/project1/boids/render/sprite_mat_pixel').text = '''<pixel shader from above>'''
op('/project1/boids/render/sprite_mat').cook(force=True)
print(op('/project1/boids/render/sprite_mat_info').text)
```

Expected: empty info text (no compile errors).

- [ ] **Step 4: Set renderTOP to HDR**

```python
r = op('/project1/boids/render/render_dbg')
r.par.format = 'rgba16float'
r.cook(force=True)
```

Expected visually: particles colored by velocity direction (rainbow), softer circular shape, additive overlap brightening dense regions.

- [ ] **Step 5: Save**

---

### Task 3.4: Bloom and tonemap

**Files:**
- Create: `/project1/boids/render/bloom_blur` (blurTOP)
- Create: `/project1/boids/render/bloom_add` (addTOP)
- Create: `/project1/boids/render/tonemap` (levelTOP)
- Create: `/project1/boids/render/null_render_out` (nullTOP)
- Rename: `render_dbg` → `render_main`

- [ ] **Step 1: Build the bloom + tonemap chain**

```python
render = op('/project1/boids/render')
r = op('/project1/boids/render/render_dbg')
r.name = 'render_main'

blur = op.TDAPI.CreateOp(render, blurTOP, 'bloom_blur', x=800, y=0)
blur.inputConnectors[0].connect(r)
blur.par.size = 24
blur.par.passes = 2

bloom_add = op.TDAPI.CreateOp(render, addTOP, 'bloom_add', x=1000, y=0)
bloom_add.inputConnectors[0].connect(r)
bloom_add.inputConnectors[1].connect(blur)

tone = op.TDAPI.CreateOp(render, levelTOP, 'tonemap', x=1200, y=0)
tone.inputConnectors[0].connect(bloom_add)
# Reinhard-ish: clamp + soft curve
tone.par.gamma1 = 1.0
tone.par.opacity1 = 1.0

null_render = op.TDAPI.CreateOp(render, nullTOP, 'null_render_out', x=1400, y=0)
null_render.inputConnectors[0].connect(tone)

# Honour the Bloomenabled toggle — if off, route renderTOP straight to null
# Cleanest: a switchTOP that selects between (a) raw r (b) tonemapped bloom_add
sw = op.TDAPI.CreateOp(render, switchTOP, 'bloom_switch', x=1100, y=200)
sw.inputConnectors[0].connect(r)        # index 0 = bloom off
sw.inputConnectors[1].connect(tone)     # index 1 = bloom on
sw.par.index.expr = "1 if op('../params').par.Bloomenabled else 0"
null_render.inputConnectors[0].disconnect()
null_render.inputConnectors[0].connect(sw)
```

- [ ] **Step 2: Verify**

```python
op('/project1/boids/render').cook(force=True)
print(op.TDAPI.CheckErrors(op('/project1/boids/render'), recurse=True))
```

Expected: no errors. `null_render_out` shows the rendered scene with optional bloom glow.

- [ ] **Step 3: Save**

---

## Phase 4 — UI Panel Structure

### Task 4.1: Panel containerCOMP with header drag bar

**Files:**
- Modify: `/project1/boids/ui/panel` — but wait, we have `/ui` as a containerCOMP. We'll work inside it.
- Create: `/project1/boids/ui/panel` (containerCOMP — the visible panel)
- Inside panel: `/project1/boids/ui/panel/header` (containerCOMP)
- Inside panel: `/project1/boids/ui/panel/body` (containerCOMP)

- [ ] **Step 1: Create the panel and its sub-containers**

```python
ui = op('/project1/boids/ui')
panel = op.TDAPI.CreateOp(ui, containerCOMP, 'panel', x=0, y=0)
panel.par.w = 360
panel.par.h = 580
# Position will be driven by panel custom params (see Step 2)
panel.par.alignorder = 0  # Manual layout

header = op.TDAPI.CreateOp(panel, containerCOMP, 'header', x=0, y=0)
header.par.w = 360
header.par.h = 28

body = op.TDAPI.CreateOp(panel, containerCOMP, 'body', x=0, y=200)
body.par.w = 360
body.par.h = 552
```

- [ ] **Step 2: Add panel custom params (Tx, Ty for drag) and make the panel's own X/Y use them**

```python
panel = op('/project1/boids/ui/panel')
page = panel.appendCustomPage('Drag')
page.appendInt('Tx')[0].default = 60
page.appendInt('Ty')[0].default = 60

# When panel is rendered standalone, we'd use par.x/par.y directly.
# When rendered into a parent panel viewer, position is via Tx/Ty above.
panel.par.tx.expr = "me.par.Tx"
panel.par.ty.expr = "me.par.Ty"
```

- [ ] **Step 3: Verify**

```python
op('/project1/boids/ui').cook(force=True)
print(op.TDAPI.CheckErrors(op('/project1/boids/ui'), recurse=True))
```

- [ ] **Step 4: Save**

---

### Task 4.2: Drag implementation via panelExecuteDAT

**Files:**
- Create: `/project1/boids/ui/panel/header/drag_exec` (panelExecuteDAT)

- [ ] **Step 1: Create the panelExecuteDAT and wire it to the header**

```python
header = op('/project1/boids/ui/panel/header')
de = op.TDAPI.CreateOp(header, panelexecuteDAT, 'drag_exec', x=400, y=0)
de.par.panel = '..'  # the header itself
de.par.select = True
de.par.drag = True
```

- [ ] **Step 2: Replace the DAT body with drag logic**

Set `/project1/boids/ui/panel/header/drag_exec` text to:

```python
# panelExecuteDAT — drag handler for the boids control panel header.
PANEL = op('/project1/boids/ui/panel')

def onSelect(panelValue):
    # Mouse went down: snapshot panel position and mouse position.
    me.store('snap_panel_x', PANEL.par.Tx.eval())
    me.store('snap_panel_y', PANEL.par.Ty.eval())
    me.store('snap_mouse_u', panelValue.owner.panel.u)
    me.store('snap_mouse_v', panelValue.owner.panel.v)

def onDrag(panelValue):
    px = me.fetch('snap_panel_x')
    py = me.fetch('snap_panel_y')
    mu = me.fetch('snap_mouse_u')
    mv = me.fetch('snap_mouse_v')
    cu = panelValue.owner.panel.u
    cv = panelValue.owner.panel.v
    PANEL.par.Tx = px + (cu - mu) * PANEL.par.w.eval()
    PANEL.par.Ty = py + (cv - mv) * PANEL.par.h.eval()
```

Apply via:

```python
op('/project1/boids/ui/panel/header/drag_exec').text = '''<paste the script above>'''
```

- [ ] **Step 3: Verify**

In the perform window or in the panel view, click-and-drag the header. The panel should follow the cursor. `Tx` and `Ty` on the panel should update live.

- [ ] **Step 4: Save**

---

### Task 4.3: Styled slider sub-component

**Files:**
- Create: `/project1/boids/ui/styled_slider` (baseCOMP — the reusable styled slider)

- [ ] **Step 1: Create the slider component shell**

```python
ui = op('/project1/boids/ui')
ss = op.TDAPI.CreateOp(ui, baseCOMP, 'styled_slider', x=400, y=0)

page = ss.appendCustomPage('Slider')
page.appendStr('Label', label='Label')
page.appendStr('Bindpath', label='Bind to (param path)')
page.appendFloat('Minv', label='Min')[0].default = 0
page.appendFloat('Maxv', label='Max')[0].default = 1
page.appendFloat('Value', label='Value')[0].default = 0.5
```

- [ ] **Step 2: Build the slider visuals as TOPs inside the component**

```python
ss = op('/project1/boids/ui/styled_slider')

# Background — translucent dark
bg = op.TDAPI.CreateOp(ss, constantTOP, 'bg', x=0, y=0)
bg.par.colorr = 0.06; bg.par.colorg = 0.07; bg.par.colorb = 0.09
bg.par.alpha = 0.0  # we want the panel's blur to show through; per-slider stays transparent
bg.par.resolutionw = 320; bg.par.resolutionh = 28

# Track — thin line, accent
track = op.TDAPI.CreateOp(ss, rectangleTOP, 'track', x=200, y=0)
track.par.size1 = 0.9; track.par.size2 = 0.07
track.par.fillcolorr = 0.12; track.par.fillcolorg = 0.14; track.par.fillcolorb = 0.18
track.par.fillalpha = 0.6
track.par.borderalpha = 0
track.par.resolutionw = 320; track.par.resolutionh = 28

# Filled portion — accent color, width = (Value - Min) / (Max - Min)
fill = op.TDAPI.CreateOp(ss, rectangleTOP, 'fill', x=400, y=0)
fill.par.size1.expr = "0.9 * max(0, min(1, (op('..').par.Value - op('..').par.Minv) / max(1e-6, op('..').par.Maxv - op('..').par.Minv)))"
fill.par.size2 = 0.07
fill.par.center1.expr = "(0.9 * 0.5 * max(0, min(1, (op('..').par.Value - op('..').par.Minv) / max(1e-6, op('..').par.Maxv - op('..').par.Minv)))) - 0.45"
fill.par.fillcolorr = 0.45; fill.par.fillcolorg = 0.85; fill.par.fillcolorb = 1.0
fill.par.fillalpha = 0.85
fill.par.resolutionw = 320; fill.par.resolutionh = 28

# Composite track + fill
comp = op.TDAPI.CreateOp(ss, compositeTOP, 'comp', x=600, y=0)
comp.inputConnectors[0].connect(track)
comp.inputConnectors[1].connect(fill)

# Label text + value text
label_txt = op.TDAPI.CreateOp(ss, textTOP, 'label_txt', x=600, y=200)
label_txt.par.text.expr = "op('..').par.Label.eval()"
label_txt.par.alignx = 'left'
label_txt.par.aligny = 'top'
label_txt.par.fontsizex = 11
label_txt.par.fontr = 0.85; label_txt.par.fontg = 0.88; label_txt.par.fontb = 0.95
label_txt.par.fontalpha = 0.9
label_txt.par.resolutionw = 320; label_txt.par.resolutionh = 28

value_txt = op.TDAPI.CreateOp(ss, textTOP, 'value_txt', x=600, y=400)
value_txt.par.text.expr = "f\"{op('..').par.Value.eval():.3f}\""
value_txt.par.alignx = 'right'
value_txt.par.aligny = 'top'
value_txt.par.fontsizex = 11
value_txt.par.fontr = 0.45; value_txt.par.fontg = 0.85; value_txt.par.fontb = 1.0
value_txt.par.fontalpha = 1.0
value_txt.par.resolutionw = 320; value_txt.par.resolutionh = 28

# Final composite
final = op.TDAPI.CreateOp(ss, compositeTOP, 'final', x=800, y=0)
final.inputConnectors[0].connect(comp)
final.inputConnectors[1].connect(label_txt)
final.inputConnectors[2].connect(value_txt)

ss.par.opviewer = 'final'  # this TOP is what the component renders as its viewer
ss.par.w = 320; ss.par.h = 28
```

- [ ] **Step 3: Mouse drag on the slider updates `Value` and the bound parameter**

```python
ss = op('/project1/boids/ui/styled_slider')
de = op.TDAPI.CreateOp(ss, panelexecuteDAT, 'slider_exec', x=1000, y=0)
de.par.panel = '..'
de.par.select = True
de.par.drag = True
de.text = '''
def onSelect(panelValue):
    update(panelValue)

def onDrag(panelValue):
    update(panelValue)

def update(panelValue):
    u = panelValue.owner.panel.u
    u = max(0.0, min(1.0, u))
    comp = panelValue.owner
    minv = comp.par.Minv.eval()
    maxv = comp.par.Maxv.eval()
    val  = minv + u * (maxv - minv)
    comp.par.Value = val
    # Bind path format: "/project1/boids/params:ParamName"
    bind = comp.par.Bindpath.eval()
    if bind and ":" in bind:
        path, parname = bind.rsplit(":", 1)
        t = op(path)
        if t and hasattr(t.par, parname):
            setattr(t.par, parname, val)
'''
```

- [ ] **Step 4: Verify**

```python
print(op.TDAPI.CheckErrors(op('/project1/boids/ui/styled_slider'), recurse=True))
```

Click and drag the slider — `Value` should update; the fill bar should grow/shrink; if `Bindpath` is set, the target parameter updates.

- [ ] **Step 5: Save**

---

### Task 4.4: Layout sections, instantiate sliders bound to `/params`

**Files:**
- Create operators inside `/project1/boids/ui/panel/body` for each parameter section.

- [ ] **Step 1: Helper function for placing a styled-slider clone**

```python
ui = op('/project1/boids/ui')
body = op('/project1/boids/ui/panel/body')
template = op('/project1/boids/ui/styled_slider')

def add_slider(name, label, bindpath, minv, maxv, y):
    inst = body.copy(template, name=name)
    inst.nodeY = y
    inst.par.Label = label
    inst.par.Bindpath = bindpath
    inst.par.Minv = minv
    inst.par.Maxv = maxv
    inst.par.Value.expr = f"op('{bindpath.split(':')[0]}').par.{bindpath.split(':')[1]}"
    return inst

PARAMS = '/project1/boids/params'

# Forces section
add_slider('sl_G',         'attraction (G)',     f'{PARAMS}:G',           0.0, 10.0, 0)
add_slider('sl_A',         'alignment (A)',      f'{PARAMS}:A',           0.0, 5.0,  -40)
add_slider('sl_C',         'repulsion (C)',      f'{PARAMS}:C',           0.0, 10.0, -80)
add_slider('sl_VC',        'vision cos',         f'{PARAMS}:Visioncos',  -1.0, 1.0,  -120)

# Geometry section
add_slider('sl_RL',        'radius long',        f'{PARAMS}:Radlong',     0.0, 5.0,  -180)
add_slider('sl_RS',        'radius short',       f'{PARAMS}:Radshort',    0.0, 2.0,  -220)
add_slider('sl_K',         'max neighbors',      f'{PARAMS}:Maxneighbors', 4,  128,  -260)
add_slider('sl_BX',        'bounds x',           f'{PARAMS}:Boundsx',     1.0, 50.0, -300)
add_slider('sl_BY',        'bounds y',           f'{PARAMS}:Boundsy',     1.0, 50.0, -340)

# Mouse section
add_slider('sl_MS',        'mouse strength',     f'{PARAMS}:Mousestrength', -10, 10,  -400)
add_slider('sl_MR',        'mouse radius',       f'{PARAMS}:Mouseradius',    0,  10,  -440)

# Render section
add_slider('sl_PS',        'particle size',      f'{PARAMS}:Particlesize',  0.001, 0.2, -500)

print('children of body:', len(body.children))
```

The `Mouseenabled` and `Bloomenabled` toggles already work via the params COMP (sim and render gate on them via expressions). Adding panel-side toggle widgets is a UX nicety, not in scope for this plan — flip them from the params dialog during testing.

- [ ] **Step 2: Verify**

Open the panel viewer. Sliders should display labels, current values from `/params`, and adjusting them should change the sim live (e.g., increase `G` → particles cluster harder).

- [ ] **Step 3: Save**

---

## Phase 5 — UI Styling: Glass

### Task 5.1: Backdrop blur sampling render-behind-panel

**Files:**
- Create: `/project1/boids/ui/panel/bg_blur` (TOP chain inside panel, beneath body)

- [ ] **Step 1: Crop render to panel rectangle, blur, place behind body**

```python
panel = op('/project1/boids/ui/panel')

# Source = the rendered scene (null_render_out from /render)
src = op('/project1/boids/render/null_render_out')

crop = op.TDAPI.CreateOp(panel, cropTOP, 'crop_behind', x=-400, y=0)
crop.inputConnectors[0].connect(src)
# Crop expressions follow panel position + size (Tx, Ty in render-window pixels)
crop.par.cropleft.expr  = "op('..').par.Tx / op('/project1/boids/composite/out_final').width"
crop.par.cropright.expr = "(op('..').par.Tx + op('..').par.w) / op('/project1/boids/composite/out_final').width"
crop.par.cropbottom.expr= "1 - (op('..').par.Ty + op('..').par.h) / op('/project1/boids/composite/out_final').height"
crop.par.croptop.expr   = "1 - op('..').par.Ty / op('/project1/boids/composite/out_final').height"

blur = op.TDAPI.CreateOp(panel, blurTOP, 'bg_blur', x=-200, y=0)
blur.inputConnectors[0].connect(crop)
blur.par.size = 16
blur.par.passes = 2

# Tinted overlay
tint = op.TDAPI.CreateOp(panel, constantTOP, 'tint', x=-200, y=200)
tint.par.colorr = 0.06; tint.par.colorg = 0.07; tint.par.colorb = 0.09
tint.par.alpha = 0.55
tint.par.resolutionw = 360; tint.par.resolutionh = 580

bg = op.TDAPI.CreateOp(panel, compositeTOP, 'panel_bg', x=0, y=0)
bg.inputConnectors[0].connect(blur)
bg.inputConnectors[1].connect(tint)
bg.par.operand = 'over'
```

(The `out_final` reference at `/project1/boids/composite/out_final` is created in Task 6.1; the expression resolves once that exists. The crop will fail safely until then.)

- [ ] **Step 2: Hairline accent stroke**

```python
panel = op('/project1/boids/ui/panel')
stroke = op.TDAPI.CreateOp(panel, rectangleTOP, 'stroke', x=200, y=0)
stroke.par.size1 = 0.998; stroke.par.size2 = 0.998
stroke.par.fillalpha = 0
stroke.par.bordercolorr = 0.45; stroke.par.bordercolorg = 0.85; stroke.par.bordercolorb = 1.0
stroke.par.borderalpha = 0.35
stroke.par.borderwidth = 1
stroke.par.resolutionw = 360; stroke.par.resolutionh = 580

bg_with_stroke = op.TDAPI.CreateOp(panel, compositeTOP, 'panel_bg_stroke', x=200, y=200)
bg_with_stroke.inputConnectors[0].connect(op('/project1/boids/ui/panel/panel_bg'))
bg_with_stroke.inputConnectors[1].connect(stroke)
bg_with_stroke.par.operand = 'over'
panel.par.bgtop = 'panel_bg_stroke'
```

(`panel.par.bgtop` is the panel's background-TOP slot. If the parameter has a different name in this TD version, run `print([p.name for p in panel.pars() if 'bg' in p.name.lower() or 'top' in p.name.lower()])` to find it.)

- [ ] **Step 3: Verify**

Once Task 6.1 connects everything: panel has a frosted-glass look with the live render visible (blurred) behind it. Drag the panel — backdrop blur follows.

- [ ] **Step 4: Save**

---

### Task 5.2: Header polish (grip, close button)

**Files:**
- Modify operators inside `/project1/boids/ui/panel/header`

- [ ] **Step 1: Add grip indicator and close button**

```python
header = op('/project1/boids/ui/panel/header')

grip = op.TDAPI.CreateOp(header, textTOP, 'grip', x=0, y=0)
grip.par.text = '·· ··'
grip.par.alignx = 'center'; grip.par.aligny = 'middle'
grip.par.fontsizex = 14
grip.par.fontalpha = 0.5
grip.par.resolutionw = 320; grip.par.resolutionh = 28

close_btn = op.TDAPI.CreateOp(header, buttonCOMP, 'close', x=300, y=0)
close_btn.par.w = 28; close_btn.par.h = 28
close_btn.par.tx = 332
close_btn.par.label = '×'
# Wire button click to toggle UI visibility
exec_dat = op.TDAPI.CreateOp(close_btn, panelexecuteDAT, 'close_exec', x=0, y=0)
exec_dat.par.panel = '..'
exec_dat.par.select = True
exec_dat.text = '''
def onSelect(panelValue):
    p = op('/project1/boids/params')
    p.par.Uivisible = not p.par.Uivisible.eval()
'''
```

- [ ] **Step 2: Verify**

Clicking the × in the header sets `/params.par.Uivisible = False`, hiding the panel (via composite logic in Task 6.1).

- [ ] **Step 3: Save**

---

## Phase 6 — Composite & Final

### Task 6.1: Final composite — panel over render

**Files:**
- Create: `/project1/boids/composite/panel_top` (panelTOP)
- Create: `/project1/boids/composite/over` (overTOP)
- Create: `/project1/boids/composite/visibility_switch` (switchTOP)
- Create: `/project1/boids/composite/out_final` (nullTOP)

- [ ] **Step 1: Build the composite chain**

```python
comp = op('/project1/boids/composite')

ptop = op.TDAPI.CreateOp(comp, panelTOP, 'panel_top', x=0, y=0)
ptop.par.panel = '../ui/panel'
ptop.par.resolutionw = 1920; ptop.par.resolutionh = 1080

over = op.TDAPI.CreateOp(comp, overTOP, 'over', x=200, y=0)
over.inputConnectors[0].connect(op('/project1/boids/render/null_render_out'))
over.inputConnectors[1].connect(ptop)

# Honour Uivisible — switch between (raw render) and (render + panel)
sw = op.TDAPI.CreateOp(comp, switchTOP, 'visibility_switch', x=400, y=0)
sw.inputConnectors[0].connect(op('/project1/boids/render/null_render_out'))  # 0 = ui hidden
sw.inputConnectors[1].connect(over)                                          # 1 = ui visible
sw.par.index.expr = "1 if op('../params').par.Uivisible else 0"

out_final = op.TDAPI.CreateOp(comp, nullTOP, 'out_final', x=600, y=0)
out_final.inputConnectors[0].connect(sw)
```

- [ ] **Step 2: Verify**

```python
op('/project1/boids').cook(force=True)
print(op.TDAPI.CheckErrors(op('/project1/boids'), recurse=True))
```

Expected: no errors. `out_final` shows the rendered flock with the glass panel composited on top. Toggle `Uivisible` on `/params` — panel disappears/reappears.

- [ ] **Step 3: Save**

---

### Task 6.2: `H` hotkey toggles panel visibility

**Files:**
- Create: `/project1/boids/ui/hotkey_in` (keyboardinDAT)
- Create: `/project1/boids/ui/hotkey_exec` (datExecuteDAT)

- [ ] **Step 1: Wire keyboard input**

```python
ui = op('/project1/boids/ui')
kb = op.TDAPI.CreateOp(ui, keyboardinDAT, 'hotkey_in', x=600, y=0)
kb.par.keys = 'h'

ex = op.TDAPI.CreateOp(ui, datexecuteDAT, 'hotkey_exec', x=800, y=0)
ex.par.dat = 'hotkey_in'
ex.par.tablechange = True
ex.text = '''
def onTableChange(dat):
    # toggle on key-down events
    if dat.numRows > 0 and dat[dat.numRows - 1, 'state'].val == '1':
        p = op('/project1/boids/params')
        p.par.Uivisible = not p.par.Uivisible.eval()
'''
```

- [ ] **Step 2: Verify**

In the perform window, press `H` — panel toggles. Rapid press cycles smoothly.

- [ ] **Step 3: Save**

---

## Final Verification Pass

- [ ] **Step 1: Full network error check**

```python
op('/project1/boids').cook(force=True)
err = op.TDAPI.CheckErrors(op('/project1/boids'), recurse=True)
print(err if err else 'No errors found')
```

Expected: `No errors found`.

- [ ] **Step 2: Acceptance signals (from spec)**

Walk through each:
1. ✅ Network builds without errors (above).
2. Set `Numparticles = 10000`. Confirm visually smooth at 60 fps.
3. Confirm visible flocking — clusters of aligned, separated particles.
4. Slide `Visioncos` from 0 → 0.95. Behavior should collapse to weakly-coupled.
5. Toggle `Mouseenabled` on; move mouse over render; particles respond.
6. Watch a particle near the edge — should wrap without visible pop.
7. Set `Numparticles = 100000`. FPS should remain interactive (>30, ideally >60). If FPS drops below 30, follow the spec's Performance plan fallbacks in order: (1) reduce `Maxneighbors` from 32 → 16 → 8, (2) reduce `Numparticles`, (3) build a TOP-based spatial-hash grid feeding `glsladvancedPOP` (separate plan needed), (4) inline brute-force in the kernel and skip `neighborPOP`.
8. Particles render as additive HSV-velocity sprites.
9. Drag the panel — backdrop blur follows.
10. Adjust a slider — sim parameter updates live.
11. Press `H` — panel toggles.

- [ ] **Step 3: Save and report**

Tell the user: "All acceptance signals pass. Final state saved."

---

## Notes for the Engineer

- **You will hit parameter-name mismatches.** Every operator-creation step has a `print([p.name for p in ...])` line near it; if you set `par.foo` and TD says "AttributeError," that print tells you the real name. This is an unavoidable cost of working across TD versions where parameter naming is unstable.
- **GLSL POP attribute access syntax** is the highest-risk single piece. Task 2.2 exists specifically to discover it. Do not skip it.
- **`poptoTOP` channel layout** (whether attributes are stacked rows, channel-packed, or one TOP per attribute) is the second risk. If Task 3.3's vertex shader can't read the right velocity, fall back to two `poptoTOP`s — one for `P`, one for `PartVel`.
- **Save often.** Without git, your only safety net is `Ctrl+S`. After each successful task, save.
- **If a task wedges, revert.** TD's undo (`Ctrl+Z`) handles most operator-level changes. For shader content changes, keep a local copy of the previous shader text before pasting new content.
