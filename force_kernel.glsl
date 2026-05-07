
// =============================================================================
//   force_kernel — computes per-particle PartForce from neighbor interactions
// =============================================================================
//
// Operator: glsladvancedPOP
// Run mode: single shader dispatch (one thread per particle)
// Output:   writes PartForce attribute (additive — see end of main)
//
// Inputs (POP attributes flowing in from upstream `nebrs`):
//   P         vec3   position of each particle
//   PartVel   vec3   velocity of each particle
//   PartForce vec3   any forces accumulated by upstream POPs (currently 0)
//   NumNebrs  int    how many valid neighbors this particle has
//   Nebr      int[K] indices of the K nearest neighbors of each particle
//
// Uniforms (set as vec0..vec3 on the operator):
//   uForces.x = G          (attraction / cohesion strength)
//   uForces.y = A          (alignment strength)
//   uForces.z = C          (repulsion / separation strength)
//   uForces.w = visioncos  (cone-of-vision dot threshold, [-1, 1])
//   uRadii.x  = Radlong    (long-range interaction radius)
//   uRadii.y  = Radshort   (short-range repulsion radius)
//   uRadii.z  = Maxneighbors (cap on neighbors processed per particle)
//   uBounds.x = bounds.x   (world-space half-width × 2)
//   uBounds.y = bounds.y
//   uMode.x   = wallmode   (0 = periodic / toroidal,  1 = bounce / reflect)
//   uMode.y   = forcemode  (0 = particle-life 1/r²,   1 = Reynolds smooth)

// Toroidal "minimum image" wrap of a displacement vector.
// Returns the SHORTEST displacement on a torus of size uBounds.
vec2 periodic_diff(vec2 d) {
    return d - vec2(uBounds.x, uBounds.y) * round(d / vec2(uBounds.x, uBounds.y));
}

void main() {
    // -------------------------------------------------------------------------
    // 1) Identify the current particle ("self")
    // -------------------------------------------------------------------------
    const uint id = TDIndex();                  // this thread's particle ID
    if (id >= TDNumElements()) return;          // skip dummy threads

    vec2 P_self = TDInPoint_P(0, id).xy;        // self position (Z ignored, 2D)
    vec2 V_self = TDInPoint_PartVel(0, id).xy;  // self velocity

    // Direction of motion for the cone-of-vision gate.
    // If V is tiny, has_dir=false → we treat all neighbors as visible.
    float V_len = length(V_self);
    bool  has_dir = V_len > 1e-3;
    vec2  V_dir = has_dir ? V_self / V_len : vec2(0.0);

    // -------------------------------------------------------------------------
    // 2) Loop bounds and active mode (uniform → all threads take same path)
    // -------------------------------------------------------------------------
    uint n = uint(TDInPoint_NumNebrs(0, id));   // actual neighbor count
    uint K = uint(uRadii.z);                    // hard cap from Maxneighbors
    bool periodic = uMode.x < 0.5;              // wall mode
    bool reynolds = uMode.y > 0.5;              // force mode

    // -------------------------------------------------------------------------
    // 3) Mode-specific accumulators. Only ONE set is filled per dispatch
    //    (the inner-loop branch on `reynolds` is uniform across the warp,
    //    so it's free; the savings are in skipping the unused arithmetic).
    // -------------------------------------------------------------------------
    //   Particle-Life style (1/r²):
    vec2 force_pl = vec2(0.0);   // total of attraction + repulsion + per-pair alignment

    //   Reynolds style (smooth):
    vec2 sep_r    = vec2(0.0);   // smooth-falloff separation push, summed over close pairs
    vec2 sum_pos  = vec2(0.0);   // sum of gated neighbor positions  (cohesion denom needs avg)
    vec2 sum_vel  = vec2(0.0);   // sum of gated neighbor velocities (alignment denom needs avg)
    uint n_used   = 0u;          // # neighbors that passed the gate (avg denominator)

    // -------------------------------------------------------------------------
    // 4) Neighbor loop. For each kth neighbor:
    //      - read its index from Nebr (skip sentinel/self)
    //      - compute displacement (with optional toroidal wrap)
    //      - accumulate forces in the active formulation
    // -------------------------------------------------------------------------
    for (uint k = 0u; k < n && k < K; ++k) {

        // Read kth neighbor index. Nebr is a uint array of size K per particle.
        uint j = TDInPoint_Nebr(0, id, k);

        // Skip empty slots (neighborPOP fills unused with 0xFFFFFFFF) and self.
        if (j == 0xFFFFFFFFu || j == id) continue;

        // Read neighbor's state.
        vec2 P_j = TDInPoint_P(0, j).xy;
        vec2 V_j = TDInPoint_PartVel(0, j).xy;

        // Displacement self → neighbor (wrapped if periodic mode active).
        vec2 diff = P_j - P_self;
        if (periodic) diff = periodic_diff(diff);

        // Magnitudes. r2 has +1e-6 to avoid div-by-zero if particles overlap.
        float r2 = dot(diff, diff) + 1e-6;
        float r  = sqrt(r2);
        vec2  dir = diff / r;       // unit vector self → neighbor

        // Cone-of-vision gate: only count neighbors in front (dot of self's
        // velocity direction with self→neighbor direction). With V_dir = 0
        // (has_dir==false) we let everyone through.
        bool gate = !has_dir || dot(V_dir, dir) > uForces.w;

        if (reynolds) {
            // ── Reynolds-style accumulation ──
            // Separation: smooth linear push within Radshort
            // (1.0 at r=0, 0.0 at r=Radshort; no singularity).
            if (r < uRadii.y) {
                sep_r -= dir * (1.0 - r / uRadii.y);
            }
            // Cohesion + alignment averaging: gather positions and velocities
            // of every long-range, gated neighbor.
            if (r < uRadii.x && gate) {
                sum_pos += P_j;
                sum_vel += V_j;
                n_used  += 1u;
            }
        } else {
            // ── Particle-Life accumulation ──
            // Repulsion at short range: AWAY from j with magnitude C/r².
            if (r < uRadii.y) {
                force_pl -= uForces.z * dir / r2;
            }
            // Attraction + per-pair alignment at long range, gated by vision cone.
            //   attraction: TOWARD j with magnitude G/r²
            //   alignment : raw V_j-V_self matching (NOT averaged at this stage)
            if (r < uRadii.x && gate) {
                force_pl += uForces.x * dir / r2;
                force_pl += uForces.y * (V_j - V_self);
            }
        }
    }

    // -------------------------------------------------------------------------
    // 5) Combine accumulators into the final force per active mode
    // -------------------------------------------------------------------------
    vec2 force;
    if (reynolds) {
        // Cohesion: steer toward the AVERAGE neighbor position.
        // Alignment: steer toward the AVERAGE neighbor velocity.
        vec2 cohes = vec2(0.0);
        vec2 align = vec2(0.0);
        if (n_used > 0u) {
            cohes = (sum_pos / float(n_used)) - P_self;   // avg_pos − self
            align = (sum_vel / float(n_used)) - V_self;   // avg_vel − self
        }
        force  = uForces.z * sep_r;     // separation (smooth), scaled by C
        force += uForces.x * cohes;     // cohesion,             scaled by G
        force += uForces.y * align;     // alignment (averaged), scaled by A
    } else {
        force = force_pl;               // Particle-Life sum is already weighted
    }

    // -------------------------------------------------------------------------
    // 6) Write result. ADD into PartForce so other force POPs downstream
    //    (e.g. mouse_force) can also contribute. The integrator zeros PartForce
    //    after using it, so each frame starts clean.
    // -------------------------------------------------------------------------
    vec3 prev = TDInPoint_PartForce(0, id);
    oTDPoint_PartForce[id] = vec3(prev.x + force.x, prev.y + force.y, prev.z);
}
