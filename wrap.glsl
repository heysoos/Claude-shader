
// =============================================================================
//   wrap — applies wall/boundary behavior to position (and velocity if bouncing)
// =============================================================================
//
// Operator: glslPOP
// Output attributes: P, PartVel  (read-write — modifies both)
//
// Uniforms:
//   uBounds.x = bounds.x        (full width  of the box, centered at 0)
//   uBounds.y = bounds.y        (full height of the box, centered at 0)
//   uMode.x   = wallmode        (0 = periodic toroidal, 1 = bounce reflect)
//
// In bounce mode we both (a) reflect position back into the box and
// (b) flip the corresponding velocity component so particles can't tunnel.

void main() {
    const uint id = TDIndex();
    if (id >= TDNumElements()) return;

    // Read input position and velocity.
    vec3 p = TDIn_P();                 // shorthand: reads P for current id
    vec3 v = TDIn_PartVel();

    if (uMode.x < 0.5) {
        // ── Periodic / toroidal wrap ─────────────────────────────────────
        // Map p.x into [-bounds.x/2, +bounds.x/2] regardless of how far out.
        // The trick: subtract the integer number of box-widths it has crossed.
        p.x -= uBounds.x * floor((p.x + uBounds.x * 0.5) / uBounds.x);
        p.y -= uBounds.y * floor((p.y + uBounds.y * 0.5) / uBounds.y);
        // Velocity unchanged in periodic mode.
    } else {
        // ── Bounce / reflect walls ───────────────────────────────────────
        float hx = uBounds.x * 0.5;    // half-width
        float hy = uBounds.y * 0.5;
        // For each wall: if the particle has crossed it, reflect position
        // back across the wall and force its velocity component to point
        // INTO the box (sign(v) made consistent with the inward direction).
        if (p.x >  hx) { p.x =  hx - (p.x - hx); v.x = -abs(v.x); }
        if (p.x < -hx) { p.x = -hx - (p.x + hx); v.x =  abs(v.x); }
        if (p.y >  hy) { p.y =  hy - (p.y - hy); v.y = -abs(v.y); }
        if (p.y < -hy) { p.y = -hy - (p.y + hy); v.y =  abs(v.y); }
    }

    // Write back. Z is preserved.
    P[id]       = vec3(p);
    PartVel[id] = vec3(v);
}
