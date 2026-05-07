
// =============================================================================
//   integrate — Forward Euler step of velocity and position
// =============================================================================
//
// Operator: glsladvancedPOP
// Output attributes: P, PartVel, PartForce  (read-write)
//
// Updates each particle:
//     V_new = V_old + (F + noise) · dt        (with vmax clip)
//     P_new = P_old + V_new · dt              (semi-implicit / symplectic-Euler)
//     PartForce reset to 0 so the next frame starts clean
//
// Uniforms:
//   uIntegrate.x = dt        (frame delta in seconds, ≈ 1/fps)
//   uIntegrate.y = vmax      (hard cap on velocity magnitude)
//   uIntegrate.z = noise     (per-particle Brownian kick scale)
//   uIntegrate.w = frame     (TD frame counter, used to vary noise per frame)

// Lightweight integer hash → float in [-1, 1].
// Used to give every (particle, frame) pair a deterministic pseudo-random kick.
// Avalanche behavior: similar inputs produce uncorrelated outputs.
float hash11(uint x) {
    x ^= x >> 16u; x *= 0x7feb352du;
    x ^= x >> 15u; x *= 0x846ca68bu;
    x ^= x >> 16u;
    return float(x) / 4294967295.0 * 2.0 - 1.0;
}

void main() {
    const uint id = TDIndex();
    if (id >= TDNumElements()) return;

    // Read current state.
    vec3 P_in = TDInPoint_P(0, id);
    vec3 V_in = TDInPoint_PartVel(0, id);
    vec3 F_in = TDInPoint_PartForce(0, id);   // sum of all upstream forces

    float dt    = uIntegrate.x;
    float vmax  = uIntegrate.y;
    float noise = uIntegrate.z;

    // Per-frame Brownian kick. Two independent hashes for x and y so noise
    // has no preferred direction. Frame counter ensures the kick changes
    // every frame; particle id ensures each particle gets a unique sequence.
    uint frame = uint(uIntegrate.w);
    float nx = hash11(id * 374761u + frame * 668265u);
    float ny = hash11(id * 668265u + frame * 374761u + 7919u);
    vec3 noise_force = vec3(nx, ny, 0.0) * noise;

    // Velocity update — note we add force×dt + noise×dt (noise is treated
    // as an instantaneous force pulse, scaled by dt so step size matters).
    vec3 V_new = V_in + (F_in + noise_force) * dt;

    // Velocity magnitude clip — preserves direction, caps speed.
    float vlen = length(V_new);
    if (vlen > vmax) V_new *= (vmax / vlen);

    // Position update using NEW velocity (semi-implicit / more stable than Euler).
    vec3 P_new = P_in + V_new * dt;

    // Write outputs. Reset PartForce so next frame's force_kernel starts fresh.
    oTDPoint_P[id]         = vec3(P_new);
    oTDPoint_PartVel[id]   = vec3(V_new);
    oTDPoint_PartForce[id] = vec3(0.0);
}
