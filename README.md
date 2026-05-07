# Claude-Shader Boids

A 2D boid / particle-life system in TouchDesigner, built **with Claude** through MCP. The project ports an older multi-species GLSL compute-shader simulation onto the newer POP (Point) family that ships with TD 2025+, with a glassmorphism control panel composited into the render.

## What this project is

The starting point was `.claude/reference_particle_shader_audioin.glsl` — a custom GLSL TOP compute shader implementing a Particle Life-style flock with multi-species interactions, attraction, alignment, repulsion, vision-cone gating, periodic boundaries, and audio reactivity. Useful, but tied to texture-buffer state management and hand-rolled feedback loops.

The new implementation uses TouchDesigner's POP family:

- `pointgeneratorPOP` seeds initial state.
- `feedbackPOP` closes the loop without `particlePOP`'s emit/death machinery.
- `neighborPOP` does GPU-accelerated K-nearest queries.
- A `glsladvancedPOP` runs the per-particle force kernel over `Nebr` indices.
- A second `glsladvancedPOP` integrates `V += F*dt` and `P += V*dt`.
- A `glslPOP` applies wall behavior (periodic wrap or bounce-reflect).

The kernel supports two physics formulations selectable from the panel: Particle Life (1/r² attraction + repulsion) and classic Reynolds boids (smooth separation + averaged cohesion/alignment).

## How Claude is wired into TouchDesigner

This project uses the [satoruhiga/claude-touchdesigner](https://github.com/satoruhiga/claude-touchdesigner) plugin for [Claude Code](https://claude.ai/code). The plugin installs a Node.js MCP server that talks to a TouchDesigner-side HTTP webserver living inside `TouchDesignerAPI.tox`. With both running, Claude can:

- Execute Python in TD (`td_execute`) — create operators, set parameters, write shader DATs.
- Query editor state (`td_pane`, `td_selection`, `td_operators`).

A copy of the API tox sits in `.claude/TouchDesignerAPI.tox` so the project travels with the right version. The plugin's skill bundle (`/touchdesigner:td-guide`) provides reference docs for the POP family.

Most of this project — every operator, every parameter binding, every shader — was created via Claude's MCP calls during a series of working sessions, with the spec and implementation plan checked into `docs/superpowers/`.

## Quick start

1. Install TouchDesigner 2025+.
2. Install the Claude Code TD plugin: `/plugin marketplace add satoruhiga/claude-touchdesigner` then `/plugin install touchdesigner@satoruhiga-claude-touchdesigner`. Set `GIT_CLONE_PROTECTION_ACTIVE=false` if Git rejects the clone (the plugin uses Git LFS).
3. Open `Main.toe` in TouchDesigner.
4. Open the `TouchDesignerAPI` component inside `/project1`. Find the `webserver1` DAT and toggle `Active = On`. (Without this, Claude can't reach TD.)
5. Middle-click `/project1/boids/composite/out_final` for the final composited view, or `/project1/boids/render/render_main` for the simulation alone.
6. Drag the panel header to move the control panel. Press `H` to toggle UI visibility. Use the `Reset Particles` button on `/project1/boids/params` to re-seed.

## Layout

```
/project1/boids/
    /params      — single source of truth for tunables
    /sim         — POP simulation chain
    /render      — particle rendering (instanced sprites + bloom + trail)
    /ui          — floating glass control panel (sliders, toggles, drag)
    /composite   — final scene+UI overlay
```

Spec: [`docs/superpowers/specs/2026-05-07-boid-particle-system-pops-design.md`](docs/superpowers/specs/2026-05-07-boid-particle-system-pops-design.md)
Plan: [`docs/superpowers/plans/2026-05-07-boid-particle-system-pops.md`](docs/superpowers/plans/2026-05-07-boid-particle-system-pops.md)

## Status

Working: simulation, rendering, UI, parameter binding, both force modes, periodic and bouncing walls, reset, hotkey, trail toggle, mouse interaction.

Open: `neighborPOP`'s `default` distribution returns the first K candidates from its spatial-hash traversal rather than the K nearest, which causes a visible cluster-lattice artifact at high density. Workaround is to set `Maxneighbors` high enough that no truncation happens (e.g. `>= density * pi * Radlong^2`), at a frame-rate cost. See `CLAUDE.md` for the full investigation.
