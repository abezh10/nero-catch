# Non-parametric catcher design and shape-policy co-design

*Research survey for nero-catch. Compiled 2026-11-25. Companion to `docs/research/related_work.md`, which covers catching systems and perception.*

**How this was checked.** Every reference in the bibliography (Section 6) was looked up on the web. Its title, authors, year and venue were matched against arXiv, the publisher, the proceedings, or the project or GitHub page. For almost all papers only the abstract, project page or metadata was read, not the full text. "The paper reports X" means the abstract or project page says so. Anything I could not confirm is marked **(unverified)**. Preprints from 2025-2026 have not been peer reviewed unless a venue is listed. Statements labelled *analysis* are my own reasoning or arithmetic, not results from a paper.

---

## 1. Summary and recommendation

**Short answer.** Yes, there are workable non-parametric representations, and you do not need a new simulator to use them. The main constraint is MJX: its cost is set by the **number of collision geoms, not by how complex the shape is**. So the practical rule is to keep a **fixed number of surface tiles** and let a high-dimensional field decide where they go. That one choice gives you three things:
- MJX speed does not change.
- Every candidate shape has the same model structure, so shapes can be batched per environment in MJX. This is what makes a shape-conditioned policy possible.
- The replay evaluator still works without changes.

**Recommended pipeline (details in Section 5):**

| Stage | Representation | Dims | Optimizer / evaluator | Main win | Main risk |
|---|---|---|---|---|---|
| **A. Quick win (1-2 weeks)** | A **normal-displacement field** (tensor-product B-spline) on the current best bowl+hood+lip surface. Optionally add an inward "rim-extension" row. The wall is thickened along the normal. | 60-150 | CMA-ES (full or sep-) or TuRBO, using the **replay evaluator** with paired throws and held-out throws | Ridges, asymmetric pockets, re-entrant lips and rest-point shaping, all fitted to the policy's real arrival distribution. Topology is fixed, so the part is always printable. | Overfitting the replay set. Replay becomes invalid if the shape moves far from the one the policy was trained on. |
| **B. Free-form (3-6 weeks)** | A **shell of an SDF/level set**: solid = {abs(psi) <= t/2} intersected with the build envelope. psi lives on a coarse B-spline grid (about 8x8x6 to 16x16x12). A buildability projection keeps only the component attached to the flange, then checks overhang. | 400-3000 raw; 16-64 latent | A **learned surrogate** of per-throw outcome, trained on millions of cheap replay throws, then CMA-ES/QD on the surrogate plus replay checks of the top-k candidates | Topology changes (baffles, slots, a second lip), still guaranteed to be one connected solid with minimum wall thickness | The optimizer exploits surrogate errors. Gaps between tiles at sharp features. |
| **C. Full co-design (4-8 weeks)** | Stage A or B shapes encoded as a 16-32-dim latent z. The **policy observes z**. In MJX each environment gets its own tile poses (batched `mjx.Model`). | z: 16-32 | Schaff-style design distribution plus CMA-ES/MAP-Elites, evaluated **closed-loop in MJX** with the conditioned policy, then specialist fine-tuning on the winner | Removes the replay "open-loop" approximation. The policy learns to aim and cushion differently for each shape. | Engineering effort. Per-env geom batching must be verified (Section 5.3). Co-design gains can be small when the body already suits the task [Zhang et al. 2025]. |

**On 95%.** *Analysis:* the numbers you already have answer most of this. With ideal sensing you get 94%; at full realism you get 60%. **Perception dominates the gap: about 34 points of it.** Shape plus control account for at most about 6 points under ideal sensing. A free-form shape can realistically move the ideal-sensing number from 94% to roughly 96-98%. It can also make the full-realism number less sensitive to aim error by widening the capture basin. But no rigid shape turns a 60% system into a 95% system when the aim error is larger than the aperture. Shape helps the full-realism number only in proportion to how much of the aim-error distribution falls just outside the current basin. Section 4.4 gives a quick way to measure that (the Rayleigh basin calculation). Published real-world catch rates with good hardware are about 75-93% (Section 4.5).

---

## 2. Representations for a free-form, contact-rich catching surface

### 2.0 Constraints that decide everything (from your setup and the MJX docs)

- **MJX geom support.** The MJX docs list PLANE, **HFIELD**, SPHERE, CAPSULE, BOX and MESH as fully implemented in MJX-JAX, with **BOX implemented as a mesh**. SDF geoms are unsupported. Convex meshes use a branchless separating-axis test (SAT), which is fine for small meshes but expensive for large ones. The guidance is about 200 vertices or fewer for convex-vs-primitive and `maxhullvert` of 64 or less. MJX-Warp supports all geom types and fixes the contact bottleneck, but it **does not support autodiff** [MuJoCo MJX docs].
- *Analysis:* because BOX is already a mesh in MJX, a convex decomposition with fewer pieces (for example CoACD with 20-40 hulls of 64 or fewer vertices) **might** be cheaper than 150-250 box tiles. This is worth a 30-minute benchmark. It is not guaranteed: SAT cost grows with vertex and face count.
- **CPU MuJoCo** (used by the replay evaluator) treats mesh collisions as convex hulls. Non-convex catchers therefore need tiles, a convex decomposition, or MuJoCo's SDF collision path. The MuJoCo changelog and source include SDF geoms that are not restricted to convex shapes. I could not verify from the official docs how to build an SDF geom from a mesh, so treat that as **(unverified)** and do not depend on it.
- **Buildability.** The part must be one connected solid attached to the flange boss, with a minimum wall thickness (about 2 mm for FDM PLA/PETG; use your printer's value) and printable overhangs in the chosen print orientation (rim-up is natural for a cup). The rule learned the hard way is: **simulate what you print.** Every candidate must pass the buildability projection *before* its tiles are generated, never after.

### 2.1 Height field / displacement map over the cup interior (recommended first)

- **What.** Displace the current inner surface S0(u,v) along its normal: S(u,v) = S0(u,v) + d(u,v)·n(u,v). Here d is a tensor-product cubic B-spline with roughly 6-10 control rows along the profile and 12-24 around the azimuth.
- A pure MuJoCo `hfield` (z = h(x,y) in the geom frame) is supported in MJX. But it is single-valued, so it cannot represent the hood overhang or a re-entrant lip. It also comes with prism-based collision semantics. One option is hfield for the bowl floor plus tiles for the hood. The simpler option is to keep tiles everywhere and let the displacement field move them.
- **Pros.**
  - Dimensionality is moderate (60-150).
  - It is smooth, and smoothness is set by the control-grid spacing.
  - Topology never changes, so connectivity is guaranteed.
  - Tile count stays fixed, so MJX cost is unchanged.
  - It can represent ridges, pockets, asymmetric hood shaping and an inward-curling lip (as a displacement of the rim row).
  - It generalizes your parametric family: the current shape is d = 0.
- **Cons.** It cannot create holes or new walls. Large displacements can make the thickened wall self-intersect where the curvature radius is less than the wall thickness. Constrain the second differences of d, or check with an SDF.
- **Gradients.** Tile poses are differentiable in d. Contact outcomes are not well-behaved (Section 3.4).

### 2.2 Free-form deformation (FFD) and cage-based deformation

- **What.**
  - FFD [Sederberg & Parry 1986] embeds the catcher in a lattice of control points, for example 4x4x4 points × 3 coordinates = 192 DOF.
  - Cage-based deformation uses mean-value coordinates of a coarse enclosing cage [Ju et al. 2005]. DiffHand [Xu et al. 2021] uses this representation for co-design of morphology and control, and Li et al. 2023 reuse it for tool morphology.
  - "Structural Affinity" [Newatia et al. 2026] adds a two-cage regularizer that makes cage-based co-design produce smoother shapes with fewer self-intersections.
- **Pros.** The deformation is a smooth map of space, so it **preserves topology and connectivity** as long as the map stays injective (check that the Jacobian determinant is positive at the tile centres and the mesh vertices). It deforms the tile centres and orientations and the CadQuery mesh in one step. Dimensionality is moderate.
- **Cons.** FFD also stretches the wall, so thickness must be re-checked; the fix is to deform the inner surface and re-thicken. A coarse lattice cannot make localized ridges. A fine lattice gives about 1000 DOF, which is too many for CMA-ES. FFD is a good alternative to 2.1 for global reshaping (aperture tilt, hood sweep). The displacement map is better for local features. They can be combined.

### 2.3 B-spline/NURBS free-form surfaces and spherical harmonics

- A free NURBS patch (for example 12x12 control points × 3 = 432 DOF) is more general than 2.1, but you then have to prevent folding and self-intersection yourself.
- Spherical-harmonic radius functions r(θ,φ) suit star-shaped closed objects. A cup with a hood is not star-shaped from any single interior point once the lip is re-entrant. *Analysis:* neither beats 2.1 in this setting. The displacement map is essentially a NURBS surface parameterized *relative to a known-good shape*, so its origin is already a good design.

### 2.4 Voxel, level-set and SDF grids, and neural implicit fields

- **What.** An implicit function on a grid or a neural field (DeepSDF [Park et al. 2019]; TOuNN/NTopo-style coordinate networks [Chandrasekhar & Suresh 2021; Zehnder et al. 2021]), with the shape at its zero level set. Fit2Form [Ha et al. 2020] already uses TSDF volumes to generate 3D gripper fingers, trained with a learned fitness predictor.
- **Best way to use it here: shell-of-a-level-set.** Do not optimize the occupied set directly. Optimize a field psi and define solid = {abs(psi) <= t/2}, so the wall is a shell around the zero surface. Then:
  - minimum thickness holds *by construction* (up to grid resolution);
  - the cavity is automatically open on whichever side the surface ends at the build envelope;
  - the remaining problem is connectivity. Flood-fill from the flange boss and discard everything not connected, then **re-evaluate the projected shape**. That rejects the "detached floating piece" failure by design.
- **Pros.** Allows full topology change: baffles, double lips, slots, internal ridges and spiral channels.
- **Cons.**
  - Raw dimensionality is very high: 64³ voxels is about 262k.
  - You need a low-dimensional parameterization (coarse B-spline control grid, a PCA/VAE latent, or a small neural field).
  - Surface-to-tile conversion must guarantee coverage with no gaps a 33.5 mm-radius ball could press through. Gap tolerance is generous, but sharp concave creases need care.
  - Marching cubes is not differentiable with respect to the field. MeshSDF [Remelli et al. 2020] shows how to get surface gradients if you ever need them.

### 2.5 Topology optimization (SIMP, level-set TO): does it apply?

- Classical TO minimizes compliance or similar objectives using **adjoint sensitivities of an elastostatic FE model**. Your catcher is effectively rigid, and the objective is a **discontinuous contact-dynamics outcome**: caught or not.
- Crashworthiness TO is the closest analogue (transient, contact-dominated). Its literature reports that sensitivities are very expensive or unavailable when contact matters. It falls back on equivalent static loads or heuristics such as hybrid cellular automata [review search; see the crash-TO note in Section 6.3].
- **Conclusion:** do not use TO solvers. **Do borrow TO's tooling:**
  - density/level-set fields with filtering and projection, for a minimum length scale;
  - overhang filters for additive manufacturing [Langelaar 2016] as a buildability projection;
  - neural-field parameterizations (TOuNN, NTopo).

### 2.6 Generative shape models (VAE or diffusion latents)

- DeepSDF auto-decoder latents [Park et al. 2019] and latent diffusion over SDFs (SDFusion [Cheng et al. 2023]) give compact latents for whole shape *classes*.
- DGDM [Xu, Ha, Song 2024] runs a geometric diffusion model over gripper-finger shapes, guided by gradients of a learned dynamics network, and reports better designs than optimization baselines. DiffuseBot [Wang et al. 2023] couples diffusion with differentiable physics for soft-robot co-design. RobotSmith [Lin et al. 2025] uses VLM agents plus simulation-based optimization to design tools.
- **For us:** no dataset of "catchers" exists, so the training corpus would be shapes you generate yourself (Stage A results plus random Stage B fields). A latent trained that way mainly *compresses* your own search space. That is useful as a 16-64-dim search space for BO and as the policy's shape input z in Stage C. It will not invent radically new concepts.
- Latent BO trained on mostly mediocre designs underperforms. Weighted retraining [Tripp et al. 2020] fixes this by periodically retraining the generator with higher weight on high-scoring designs.

### 2.7 Compositional pipelines (sphere and box unions)

- Your sim already is a union of boxes. A compositional representation would make the **tile set itself the genotype**: N boxes with free poses, plus a "skin" operation that fuses them into a printable solid (for example a union of thickened tiles, then a smooth union).
- *Analysis:* do not do this directly.
  - The genotype has about 7N ≈ 1000-1750 DOF.
  - Most random configurations cannot be built.
  - The tiles in the sim would differ from the printed part wherever the skinning smooths things over, which is exactly the sim/print mismatch you want to avoid.
- It is better to always *derive* tiles from a buildable surface (2.1/2.2/2.4).
- SDRS [Ye et al. 2024] is a recent shape-differentiable simulator that models robots as unions of convex polyhedra. It is relevant if you later want gradients with respect to convex pieces.

### 2.8 Learned gripper, tool and finger design (closest prior art)

- **Passive, fixed-geometry end effectors.**
  - Computational Design of Passive Grippers [Kodnongbua et al. 2022] jointly optimizes a 3D-printable passive gripper shape *and* its insertion trajectory. This is the closest analogue to "rigid passive part plus arm motion".
  - Fit2Form [Ha et al. 2020] uses a TSDF generator plus a fitness network.
  - DGDM [Xu et al. 2024] uses diffusion plus dynamics-network guidance for sensor-less fingers.
- **Tools plus policy.**
  - Learning to Design and Use Tools [Liu et al. 2023] trains a designer policy and a design-conditioned controller jointly with RL.
  - Li et al. 2023 learn tool shape with differentiable simulation.
  - CageCoOpt [Dong et al. 2024] co-optimizes morphology with multi-task BO and the policy with RL, guided by a caging-robustness metric. A caging or escape-energy metric is a good analogue of a *capture basin*.
  - Latent Diffeomorphic Co-Design [Ikemura et al. 2026] combines a latent diffeomorphic end-effector shape with a design-conditioned RL policy.
- **Hands and voxel bodies.** DiffHand [Xu et al. 2021]; Emergent Hand Morphology [Pan et al. 2021], which uses BO over hand designs; House of Dextra [Fay et al. 2025], with one morphology-conditioned policy across generated hands and design-to-hardware in under 24 h; Evolution Gym [Bhatia et al. 2021], with voxel soft robots and co-evolution baselines.
- **Catcher or capture-basin geometry specifically.** I found **no paper that optimizes the geometry of a rigid ball-catching cup.** Catching papers use nets, baskets, lacrosse heads [Abeyruwan et al. 2023], hands, or compliant mechanisms [Chen et al. 2024; Tassi et al. 2025]. They optimize the *motion*, not the receptacle. This looks like a genuine gap.

---

## 3. Optimizers and co-design methods

### 3.1 CMA-ES in high dimension

- Full CMA-ES stores an n×n covariance. Its rank-mu learning rate scales roughly as 1/n², so it needs on the order of n² evaluations to learn a full covariance [Hansen tutorial]. It is very effective up to about 100 dims, workable to about 300, and wasteful beyond that.
- sep-CMA-ES (diagonal covariance) has linear time and space cost. It learns faster on near-separable problems and also beats full CMA-ES on Rosenbrock above about 100 dims [Ros & Hansen 2008].
- *Analysis* for a 100-dim displacement field:
  - population λ ≈ 4 + 3 ln n ≈ 18; double it for noise;
  - expect about 3k-10k evaluations;
  - at 2000 throws / 70 throws/s ≈ 29 core-s per evaluation, that is 25-80 core-hours, or about 1-3 h on 32 cores.
- **Noise handling matters as much as the optimizer.** With p ≈ 0.9 and 2000 throws, the binomial standard error is about 0.67%. Use **common random numbers** (the same throw subset for every candidate in a generation). Re-draw the subset each generation so the search does not overfit 2000 specific throws. Re-evaluate the incumbent, and hold out a final test set.
- evosax [Lange 2022] provides JAX-native CMA-ES and sep-CMA-ES if you later move evaluation onto GPU (Stage C).

### 3.2 Bayesian optimization (including in latent spaces)

- TuRBO [Eriksson et al. 2019] uses local trust-region GPs with bandit allocation. It was built for high-dimensional problems with thousands of evaluations, and it reported strong results on RL and robotics benchmarks. It is a credible alternative to CMA-ES for 50-200 dims with batch evaluation.
- Latent BO plus weighted retraining [Tripp et al. 2020] is the right recipe if you search a learned latent (2.6).
- GlobDiff [Antonova et al. 2022] combines BO with semi-local "leaps" because contact-rich differentiable-sim landscapes are rugged. This is a useful hybrid if you try gradients.

### 3.3 Quality-diversity (MAP-Elites, CMA-ME)

- MAP-Elites [Mouret & Clune 2015] keeps an archive of the best design per cell of a behaviour/feature grid. CMA-ME [Fontaine et al. 2020] seeds CMA-ES "emitters" from the archive and reports more than double the QD performance of MAP-Elites. pyribs [Tjanaka et al. 2023] is the maintained implementation, including CMA-MAE.
- **Why QD is attractive here.** Co-adaptation re-ranks designs: the best shape for the *current* policy is not necessarily the best after fine-tuning. An archive organized by interpretable descriptors (aperture area, depth, hood azimuth, mass) gives a **diverse shortlist** to fine-tune the policy on. It also gives the training distribution for a shape-conditioned policy (Stage C).

### 3.4 Differentiable simulation (MJX-JAX)

- MJX-JAX is "mostly" differentiable. MJX-Warp is not differentiable at all [MJX docs].
- Theory and experiment both warn about contact:
  - First-order gradients through stiff or discontinuous dynamics can be biased or high-variance, and zeroth-order or α-order blends are more robust [Suh et al. ICML 2022].
  - Randomized-smoothing "bundled" gradients behave better through contact [Suh, Pang, Tedrake 2022].
  - Contact-rich landscapes are globally rugged [Antonova et al. 2022].
  - The differentiable-simulator review [Newbury et al. 2024] reaches the same conclusion about contact gradients.
- A **bouncing ball** is the worst case: a small change in shape changes the number and order of impacts.
- *Analysis* (recommendation): do not use catch/no-catch gradients. If you want gradients at all, use a smooth surrogate objective and only for local refinement in Stage A/B. Examples: the ball's kinetic energy relative to the catcher about 100 ms after first contact; the signed distance of the ball centre below the rim plane; the time-integrated outward velocity. Always confirm with the zeroth-order replay score. Hardware-as-Policy [Chen et al. 2020] and DiffHand show gradient co-design working, but on tasks with persistent contact, not ballistic rebounds.

### 3.5 Surrogate models (learned fitness)

- Fit2Form trains a fitness network that supervises a shape generator. DGDM trains a task-agnostic dynamics network whose gradients guide diffusion. Luck et al. 2019 reuse the learned Q-function to score new designs *without* new rollouts and report needing far fewer prototypes.
- **For us** (*analysis*), the replay evaluator generates labelled data cheaply. 1000 shapes × 2000 throws = 2M labelled throws ≈ 8 core-hours.
- Train a **per-throw outcome classifier** f(local geometry, ball state relative to the catcher at first contact, catcher twist) → {caught, bounce-out, rim, miss}. Encode geometry *locally*, for example as SDF samples on a small grid in the impact frame, or as displacement-field coefficients near the impact (u,v). That lets the classifier generalize across shapes.
- Design fitness is then the mean of f over the policy's recorded arrival distribution. It is differentiable, and thousands of times faster than replay. Validate the top-k by replay and add those results back to the training set (active learning). This is what makes Stage B affordable.

### 3.6 Joint shape and policy co-design (RL plus design search)

- **Design distribution plus design-conditioned policy.** Schaff et al. 2018 keep a distribution over design parameters and train one PPO policy that *sees the design parameters*, shifting the distribution toward better designs. This is the template for Stage C.
- **Data-efficient co-adaptation** [Luck et al. 2019]: SAC plus Q-function-based design evaluation. This is your current loop (optimize shape on replay, then fine-tune), with an extra cheap evaluator.
- **Universal or morphology-conditioned policies.** Shared modular policies [Huang et al. 2020]; MetaMorph transformers [Gupta et al. 2022]; House of Dextra's morphology-conditioned policy for hand design [Fay et al. 2025]; Liu et al. 2023's design-conditioned tool controller. All show one policy controlling many bodies. For us the "body" differs only in a 16-32-dim shape code, which is far easier than their variable-topology cases.
- **Design as part of the policy.** Transform2Act [Yuan et al. 2022] makes design a set of policy actions; Hardware as Policy [Chen et al. 2020] puts mechanical parameters into the differentiable computation graph. Elegant, but more machinery than needed for a single rigid part.
- **Evolution plus learning at scale.** DERL [Gupta et al. 2021] uses asynchronous tournament evolution with RL inner loops. Evolution Gym provides co-evolution baselines.
- **Caveat.** "Co-design is powerful and not free" [Zhang et al. 2025] finds that joint optimization helps most when the body is poorly suited to the task. When the initial body is already capable, controller-only optimization often matches it. Your shape is already good under ideal sensing (94%), so expect a modest co-design gain, concentrated in the bounce-out failure mode.

---

## 4. Capture physics and whether 95% is feasible

### 4.1 What a rigid catcher can and cannot do with e ≈ 0.75

- *Analysis:*
  - Each impact keeps about e² ≈ 56% of the *normal* kinetic energy relative to the surface. The tangential part is lost to friction and spin, which for a felt tennis ball is significant and depends on angle and spin: tennis balls grip and slip and pick up a lot of spin [Cross 2002].
  - After k normal impacts the fraction of normal energy left is about 0.56, 0.32, 0.18, 0.10 for k = 1, 2, 3, 4.
  - A rigid passive catcher therefore cannot absorb energy. It can only (i) **reduce relative impact speed** through the arm's motion and (ii) **force several impacts before the ball can find an exit**, routing each rebound back into another wall or downward.
- The levers, ranked by expected effect for a rigid part:
  1. **Policy cushioning / velocity matching** (control, not shape). Reducing the relative normal velocity at first impact is the single biggest bounce-out lever. IMA-Catcher [Tassi et al. 2025] plans the robot velocity to match the object's before contact, then dissipates energy with a learned post-catch controller. CushionCatch [Chen et al. 2024] reports a 28.7% drop in impact torque, 98.7% success in simulation and 92.6% in the real world. Note that it uses a *compliant* mechanism.
  2. **Re-entrant aperture ("lobster-pot" lip).** A rim that curls inward so that the exit cone, seen from inside, is smaller than the entry cone. The ball enters along the throw direction, while rebounds are spread out and mostly hit the lip underside. The displacement field can express this as an inward rim row, and the hood is already a partial version.
  3. **Focusing concavity and the rest point.** A curved back wall, like a jai alai cesta, a lacrosse pocket, or the paraboloid in wedge-billiard studies [Hartl et al. 2011], sends first rebounds toward a predictable region. Shape that region so it sends the ball *down* into the rest pocket rather than back out. In the gravitational-billiard model, the parabola gives stable periodic motion and the wedge gives chaotic motion. *Analysis:* smooth concave focusing is more predictable, and therefore easier for a policy to exploit, than sharp wedges or baffles.
  4. **Ridges and baffles.** These add impacts but make outcomes chaotic and sensitive to sim error such as restitution, friction and tile discretization. I would allow them in the search but **regularize them with domain-randomized evaluation** (randomized e and friction during replay). Otherwise the optimizer will tune them to the simulator's exact contact model.
  5. **Rigid "one-way flaps".** These are impossible without a hinge. A rigid analogue is a sawtooth or louvred inner wall that is steep facing the exit and shallow facing the entry, which acts as a rectifier for sliding and rolling. It is untested in any paper I could find; treat it as speculative.
  6. **Conforming to the arrival distribution.** Replay gives the empirical distribution of the ball's position, velocity and spin in the catcher frame at first contact. Making the aperture and back wall *anisotropic* (larger where aim errors concentrate, angled to face the dominant approach direction) is the clearest gain from going beyond axisymmetric shapes.
- **Sim fidelity warning.** MuJoCo models restitution through soft-contact `solref`/`solimp` parameters, not an explicit coefficient. Felt-ball spin and tangential restitution [Cross 2002] are hard to reproduce. Run a sysid bounce test on the *printed* surface material (normal and oblique drops, with and without spin) before trusting any optimizer that exploits multi-bounce geometry.

### 4.2 Funnels, capture basins and caging (theory to borrow)

- **Sequential composition / funnels** [Burridge, Rizzi, Koditschek 1999]: controllers are designed so that each one's basin of attraction feeds the next. A paddle robot catches a thrown ball by batting it repeatedly until it rests on the paddle. The useful framing is to judge the catcher-plus-policy by the *size of its basin* in the space of arrival states, not by one nominal throw.
- **Caging / escape energy** (CageCoOpt): a minimum-escape-energy metric is a smooth proxy for "how hard is it for the ball to get out". *Analysis:* a geometric proxy you can compute without simulation is the minimum height the ball centre must climb to leave the cup from the rest pocket, combined with an exit-cone solid angle. This is useful as a secondary QD descriptor or as a surrogate feature.
- **Ball-in-cup and kendama** [Kober & Peters 2011; Bujarbaruah et al. 2020]: the cup geometry is fixed and success comes from motion learning. They confirm that a moving cup and the timing of capture are learnable. They contribute nothing on cup shape.

### 4.3 Where the ceiling is (perception vs shape vs control)

- Your own ablation is the best evidence: **94% ideal sensing vs 60% full realism**. So about 34 points are perception (latency, 60 fps triangulation, spin estimation, EKF error at the intercept) and 6 points are shape plus control under ideal sensing.
- `related_work.md` records an earlier factor ablation: no-spin 72.4%, fixed 20 ms latency 50%, single camera 16.5%, against a 43% baseline at that time. That also says sensing and prediction error dominate.
- Shape can only shrink the part of the gap where the aim error lands *just outside* the basin. Measure that directly (4.4) before investing in Stage B or C.

### 4.4 A quick basin calculation (*analysis*)

- Assume the in-plane aim error at the intercept is roughly isotropic Gaussian with per-axis σ. Then the catch probability for an effective capture radius R (aperture radius minus the margin needed to avoid rim hits) is P = 1 − exp(−R²/2σ²).
- For P = 0.95 you need R ≈ 2.45σ. For P = 0.80, R ≈ 1.79σ. For P = 0.60, R ≈ 1.35σ.
- So going from 60% to 95% from aperture alone means enlarging the effective capture radius by about 1.8× (area 3.3×) at the *current* aim error. That is likely beyond what the arm's payload, inertia and clearance allow.
- What to do: from the full-realism replay, compute the aim-error distribution in the catcher frame and the per-throw failure modes (miss, rim, bounce-out). If most failures are misses beyond about 1.5× the aperture radius, shape cannot fix them. If many are rim hits and bounce-outs, Stage A/B are worth it.

### 4.5 Published reference points (real hardware, different setups)

- Frese et al. 2001: about 75% of "benevolent" throws trackable well enough to catch. This figure comes from a KTH poster about the same line of work, so it is **(unverified)** for that paper.
- Bäuml et al. 2010: more than 80% with a hand-arm system.
- Kim, Shukla & Billard 2014: catching irregular objects in flight.
- CushionCatch: 92.59% real, 98.70% sim, with a *compliant* catching mechanism.
- None of them use a passive rigid cup with a bouncy ball and 60 fps webcams. *Analysis:* 95% in simulation at full realism would be at or above the best published *real* numbers. It is a reasonable sim target only if perception error improves substantially.

---

## 5. Recommended pipeline

Common infrastructure, built once:

1. **`surface → (tiles, solid)` contract.** Every representation produces an *inner surface* plus a wall thickness t. Two functions consume it:
   - `tiles(surface, N)`: exactly N tangent boxes, each 3 mm thick and about 14 mm on a side (as in `gen.py`), placed by a fixed (u,v) or blue-noise sampling. Box size is chosen so that the gap between neighbours is less than about 5 mm, much smaller than the 33.5 mm ball radius.
   - `solid(surface, t)`: thickens the surface, applies a union with the flange boss, and checks the result is manifold.

   Because N is fixed, the MJX model structure is identical for every shape.
2. **Buildability gate**, run before any physics:
   - (a) a single connected component that contains the boss (voxel flood fill at 1 mm, or `manifold3d` component count);
   - (b) minimum wall ≥ t_min, checked by sampling the SDF of the solid (the medial thickness should be at least t_min/2 everywhere);
   - (c) overhang: the fraction of downward-facing area steeper than about 50° from vertical in the print orientation is below a limit (or apply a layer-wise filter [Langelaar 2016] in Stage B);
   - (d) mass and centre-of-mass limits for the arm payload;
   - (e) no self-intersection.

   Shapes that fail are repaired by projection (Stage B) or rejected with a penalty (Stage A). **Always simulate the post-projection geometry.**
3. **Mesh tools.**
   - `manifold3d` [Manifold library]: guaranteed-manifold booleans and a level-set mesher from SDFs. It recommends 3MF/glTF over STL to keep manifoldness.
   - `trimesh`: I/O, connected components, ray tests.
   - `skimage.measure.marching_cubes` [Lorensen & Cline 1987] as a fallback mesher.
   - OpenVDB [Museth 2013] if you want sparse narrow-band SDFs, offsets and morphological operations at high resolution.
   - CoACD [Wei et al. 2022] for convex decomposition experiments.
   - Keep CadQuery for the boss and mount interface, and union the free-form shell with it in `manifold3d`.
4. **Evaluation protocol.**
   - Replay with common random numbers per generation.
   - Domain-randomized restitution and friction in replay, to avoid exploiting the contact model.
   - A held-out set of 2000 throws for the final ranking.
   - Report per-failure-mode rates.
   - A **trust region** on the shape change from the policy's training shape, because replay is open-loop. Agreement is 91% today and will degrade as shapes diverge. Re-validate agreement on a sample of throws with closed-loop CPU rollouts when the shape changes a lot.

### 5.1 Stage A: displacement field on the current shape (quickest win)

- **Representation.**
  - Base: the current best parametric surface S0(u,v) (bowl, hood and lip already in `gen.py`).
  - Displacement d(u,v): a cubic B-spline with 8 profile × 16 azimuth = 128 coefficients, bounded to ±12 mm, with a C2 penalty on second differences.
  - Optionally add one "rim curl" row (16 coefficients) that moves the last profile row inward along the rim tangent, which makes a re-entrant lip possible.
  - Optionally keep the 11-20 base parameters free at low σ. Total about 130-160 dims. Start with only d (128) and the base frozen.
- **To tiles.** Move each existing tile along the displaced surface: its centre is S(u_i,v_i), its frame comes from ∂S/∂u, ∂S/∂v and the normal. Count and size are unchanged. Re-check coverage where the stretch factor is above 1.3 (subdivide by a fixed rule, or cap the stretch with a penalty).
- **To print.** Sample S on a fine (u,v) grid → build a triangle mesh → offset by t along the normal (or SDF shell) → `manifold3d` union with the boss → 3MF/STL. Self-intersection appears where curvature radius < t; prevent it with the C2 penalty and check with `manifold3d`.
- **Optimizer.** CMA-ES (full, n ≈ 128, λ ≈ 24-32) or sep-CMA-ES for speed, starting at d = 0 with σ ≈ 3 mm. Run TuRBO in parallel as a check if you have time.
- **Compute** (*analysis*): about 30 core-s per evaluation; 5k evaluations ≈ 42 core-h ≈ 1.3 h on 32 cores. Each co-adaptation round adds a policy fine-tune on the GPU.
- **Expected gain.** Reduced bounce-out and rim failures, and an anisotropic aperture matched to the aim-error distribution. Realistic: a few points at ideal sensing, and a few points at full realism if rim hits and bounce-outs are a large share of failures (check with 4.4 first).
- **Risks.** Overfitting the replay (mitigate with re-drawn throw subsets and a held-out set); exploiting the contact model (mitigate with randomized e and friction); replay becoming invalid after large changes (mitigate with a trust region and fine-tuning every round).

### 5.2 Stage B: free-form SDF shell with buildability projection and a surrogate

- **Representation.**
  - psi(x) is a trilinear or cubic B-spline field on a coarse control grid over the build envelope, for example 12×12×10 = 1440 coefficients over about 200×200×150 mm. It is initialized as the signed distance to the Stage A surface, so Stage B starts from Stage A's best.
  - Solid = {abs(psi) <= t/2} ∩ envelope, unioned with the boss.
  - For search, either use the raw coarse grid with a surrogate, or compress to a 16-64-dim latent: PCA, or a small VAE/auto-decoder over a corpus of Stage A results plus random perturbations [DeepSDF-style], with weighted retraining [Tripp et al. 2020].
- **Projection** (applied to every candidate):
  - keep only the component connected to the boss;
  - morphological opening with radius t_min/2 to remove slivers;
  - optional layer-wise overhang filter [Langelaar 2016];
  - recompute psi from the projected solid.

  The optimizer's genotype can be repaired in place (Lamarckian) or left alone (Baldwinian). For CMA-ES, Lamarckian repair with a penalty on the projection distance works well in practice (*analysis*).
- **To tiles.** Mesh the inner skin with `manifold3d` LevelSet or marching cubes, then place exactly N tiles by blue-noise (Poisson-disk) sampling of the *ball-facing* side. Exclude the outer skin: the ball only ever touches the inner side and the rim, so include the rim edge band. Orient each tile by the local normal. Check that coverage gaps are below about 5 mm. Alternatively use CoACD hulls (64 or fewer vertices each), *if* the MJX benchmark in 2.0 shows them to be cheaper.
- **To print.** Use the same mesh: `manifold3d` union with the boss → 3MF.
- **Optimizer.**
  1. Generate about 500-2000 diverse shapes, using Stage A's archive plus random fields, and replay each on 1000-2000 throws. That is about 4-16 core-h for 0.5-2M labelled throws.
  2. Train the per-throw outcome surrogate (3.5).
  3. Run CMA-ES or CMA-ME on surrogate fitness. The surrogate is differentiable, so Adam on the latent with random restarts also works.
  4. Replay the top 20, add them to the data, retrain, and repeat 5-10 rounds.
  5. Use MAP-Elites/CMA-ME (pyribs) with descriptors such as aperture area, depth and exit-cone angle to keep a diverse set for Stage C.
- **Optional gradient refinement.** MJX-JAX gradients of a *smoothed* objective (3.4) with respect to the B-spline coefficients, through tile poses, with randomized smoothing [Suh et al. 2022]. Use it only as a local polish, and confirm by replay.
- **Compute.** Dominated by the replay data. Surrogate training takes minutes to an hour on the GPU. Total roughly 1-3 days wall-clock including iterations.
- **Risks.**
  - The optimizer exploits the surrogate (mitigate with an ensemble or uncertainty penalty and frequent replay checks).
  - Chaotic multi-bounce features overfit the sim (mitigate with domain randomization of e and friction, and smoothness or length-scale filtering of psi).
  - Tile discretization at sharp creases (enforce a minimum feature size of at least 10 mm through the control-grid spacing).
  - Print support material inside re-entrant features (check overhang in the rim-up orientation; consider printing upside-down or splitting into two bonded parts only as a last resort, since a bonded part is a second failure point).

### 5.3 Stage C: full co-design with a shape-conditioned policy

- **Shape code.** z = the 16-32-dim latent from Stage B (or PCA of the Stage A displacement coefficients). Optionally add a few interpretable descriptors (aperture centre offset, depth, hood azimuth).
- **Policy.** Append z to the actor and critic observations. This is the Schaff et al. 2018 / Liu et al. 2023 / House of Dextra pattern.
- **MJX batching.** Keep the tile count N fixed and give each environment its own `geom_pos`, `geom_quat` and `geom_size` through the batched `mjx.Model`. The MJX docs describe batching `mjx.Model` as the mechanism for domain randomization. Things to verify:
  - (i) these fields are not "structural" numpy fields that force recompilation;
  - (ii) broadphase bounds (`geom_rbound`/`geom_aabb`) are recomputed or set conservatively;
  - (iii) body mass and inertia are updated per shape.

  If per-env geometry turns out to be awkward, use K discrete shapes as K pre-compiled models in separate env groups. That is less elegant but simple.
- **Loop.**
  1. Initialize the shape distribution from the Stage B QD archive (about 50-200 shapes).
  2. Train PPO with a shape sampled per environment per episode, keeping your domain randomization.
  3. Outer loop: CMA-ES (or CMA-ME) over z, scored **closed-loop in MJX** with the conditioned policy. For example 64 shapes × 64 throws per 4096-env batch, which removes the replay approximation.
  4. Move the training distribution toward the current population (Schaff).
  5. Repeat until the improvement stalls.
  6. Fine-tune a specialist policy on the final shape (Luck-style co-adaptation), validate with full replay and closed-loop CPU rollouts, then print.
- **Compute** (*analysis*): multi-shape PPO is probably about 1.5-3× your current single-shape training time, depending on how diverse the shapes are. Closed-loop shape evaluation runs at MJX speed, much faster than replay per throw.
- **Risks.**
  - Engineering of per-env geometry.
  - Policy capacity and interference across very different shapes (keep the distribution in a trust region).
  - Small gains if the shape is already near-optimal for the task [Zhang et al. 2025].
  - The real-world gap is still dominated by perception.

### 5.4 Ordering advice (*analysis*)

1. **First**, run the 4.4 analysis on full-realism replays: the aim-error distribution versus the aperture, and failure modes by type. This tells you the shape-addressable fraction of failures.
2. Run Stage A immediately. It reuses everything you have, and its outputs (an archive and a displacement-coefficient corpus) feed Stages B and C.
3. In parallel, keep working on perception (latency, spin, frame rate or exposure, EKF tuning). That is where most of the 60 → 95 gap is.
4. Do Stage B only if Stage A plateaus with bounce-outs and rim hits still a large share of failures.
5. Do Stage C when you expect to iterate shapes repeatedly. It also makes the policy robust to print tolerances, which is a side benefit.

---

## 6. Annotated bibliography

Unless noted, only the abstract, project page or metadata was read.

### 6.1 Shape design for grippers, tools and passive end effectors

1. **M. Kodnongbua, I. Good, Y. Lou, J. Lipton, A. Schulz. "Computational Design of Passive Grippers." *ACM Trans. Graph.* 41(4), Art. 149 (SIGGRAPH 2022).** DOI 10.1145/3528223.3530162. arXiv:2306.03174. Project: https://homes.cs.washington.edu/~milink/passive-gripper
   A generative tool that outputs a 3D-printable passive gripper *and* the arm's insertion trajectory for a given object, validated physically on 22 objects. It is the closest analogue to a rigid passive part co-designed with arm motion, and its emphasis on printability and joint shape-trajectory optimization maps directly to our problem.

2. **H. Ha, S. Agrawal, S. Song. "Fit2Form: 3D Generative Model for Robot Gripper Form Design." CoRL 2020, PMLR 155.** arXiv:2011.06498. https://fit2form.cs.columbia.edu/
   Generates parallel-jaw finger geometry as TSDF volumes, supervised by a learned fitness predictor, and reports more robust grasps than baselines. It is a template for Stage B: a volumetric SDF representation plus a learned fitness surrogate.

3. **X. Xu, H. Ha, S. Song. "Dynamics-Guided Diffusion Model for Sensor-less Robot Manipulator Design." arXiv:2402.15038, 2024 (revised 2025).** https://arxiv.org/abs/2402.15038 · https://dgdm-robot.github.io. Venue **(unverified)**; one secondary source says CoRL 2024.
   A geometric diffusion model over finger shapes, guided by gradients of a task-agnostic dynamics network, for open-loop sensor-less manipulation. It shows the "generative shape prior plus learned-dynamics guidance" route if you build a shape latent (Stage B/C).

4. **Z. Liu, S. Tian, M. Guo, C. K. Liu, J. Wu. "Learning to Design and Use Tools for Robotic Manipulation." CoRL 2023, PMLR 229:887-905.** arXiv:2311.00754. https://robotic-tool-design.github.io
   A designer policy outputs tool parameters and a design-conditioned controller uses the tool, trained jointly with RL. It is a direct precedent for Stage C's shape-conditioned policy.

5. **M. Li, R. Antonova, D. Sadigh, J. Bohg. "Learning Tool Morphology for Contact-Rich Manipulation Tasks with Differentiable Simulation." ICRA 2023, pp. 1859-1865.** DOI 10.1109/ICRA48891.2023.10161453. arXiv:2211.02201.
   Learns tool shapes with differentiable physics, using DiffHand's cage-based morphology, and transfers them to a real robot. It is evidence that gradient-based shape learning can work for contact tasks. Their tasks have sustained contact, not ballistic bounces.

6. **Y. Dong, S. Han, X. Cheng, W. Friedl, R. I. Cabral Muchacho, M. A. Roa, J. Tumova, F. T. Pokorny. "CageCoOpt: Enhancing Manipulation Robustness through Caging-Guided Morphology and Policy Co-Optimization." arXiv:2409.11113, 2024.** https://arxiv.org/abs/2409.11113
   Bi-level co-design: RL for the policy and multi-task BO for morphology, both guided by a minimum-escape-energy caging metric. The caging/escape-energy idea is a good smooth proxy for "the ball can't get out".

7. **K. Ikemura, Y. Dong, F. T. Pokorny. "Latent Diffeomorphic Co-Design of End-Effectors for Deformable and Fragile Object Manipulation." arXiv:2602.17921, 2026.** https://arxiv.org/abs/2602.17921
   Combines a latent diffeomorphic end-effector shape parameterization with a bi-level, design-conditioned RL pipeline and point-cloud policy distillation. A recent example of the "latent shape plus design-conditioned policy" architecture recommended for Stage C. Not peer reviewed.

8. **C. Lin, H. Yuan, Y. Wang, X. Qiu, T.-H. Wang, M. Guo, B. Wang, Y. Narang, D. Fox, C. Gan. "RobotSmith: Generative Robotic Tool Design for Acquisition of Complex Manipulation Skills." NeurIPS 2025.** arXiv:2506.14763. https://umass-embodied-agi.github.io/RobotSmith
   VLM agents propose tool designs, which are then refined by physics-simulation-based optimization of tool and trajectory. Useful mostly as a pointer to LLM/VLM-proposed seeds for a QD archive; it is less relevant to fine geometry.

### 6.2 Co-design of morphology and control

9. **J. Xu, T. Chen, L. Zlokapa, M. Foshey, W. Matusik, S. Sueda, P. Agrawal. "An End-to-End Differentiable Framework for Contact-Aware Robot Design" (DiffHand). RSS 2021.** arXiv:2107.07501. https://diffhand.csail.mit.edu
   Co-optimizes morphology and control with analytic contact gradients, using cage-based deformation for shape. It is the reference for cage/FFD shape parameterization in co-design (Section 2.2).

10. **C. Schaff, D. Yunis, A. Chakrabarti, M. R. Walter. "Jointly Learning to Construct and Control Agents using Deep Reinforcement Learning." arXiv:1801.01432, 2018.** Venue beyond arXiv **(unverified)**. Project: https://home.ttic.edu/~cbschaff/nlimb
    Keeps a distribution over designs and trains one policy that receives the design parameters, moving the distribution toward better designs. It is the core template for Stage C.

11. **K. S. Luck, H. Ben Amor, R. Calandra. "Data-efficient Co-Adaptation of Morphology and Behaviour with Deep Reinforcement Learning." CoRL 2019, PMLR 100:854-869.** arXiv:1911.06832.
    Reuses past designs and behaviours, with the learned Q-function evaluating candidate designs, to cut the number of prototypes. This is your current co-adaptation loop plus a cheap learned design evaluator.

12. **T. Chen, Z. He, M. Ciocarlie. "Hardware as Policy: Mechanical and Computational Co-Optimization using Deep Reinforcement Learning." CoRL 2020, PMLR 155:1158-1173.** arXiv:2008.04460. https://roamlab.github.io/hwasp
    Treats mechanical parameters as part of an auto-differentiable policy graph and optimizes them with policy-gradient RL, with a physical prototype. Relevant if you want to differentiate through shape parameters within PPO, though bouncing contact limits this.

13. **Y. Yuan, Y. Song, Z. Luo, W. Sun, K. M. Kitani. "Transform2Act: Learning a Transform-and-Control Policy for Efficient Agent Design." ICLR 2022 (oral).** arXiv:2110.03659. https://sites.google.com/view/transform2act
    One policy first applies design actions and then controls the result, so experience is shared across designs. A heavier alternative to Stage C. Its sharing argument supports the shape-conditioned policy idea.

14. **W. Huang, I. Mordatch, D. Pathak. "One Policy to Control Them All: Shared Modular Policies for Agent-Agnostic Control." ICML 2020, PMLR 119.** arXiv:2007.04976. Code: https://github.com/huangwl18/modular-rl
    A single modular policy controls more than 20 morphologies and generalizes to unseen ones. Evidence that one policy can span a design family. Ours is easier (a fixed arm with a variable catcher code).

15. **A. Gupta, L. Fan, S. Ganguli, L. Fei-Fei. "MetaMorph: Learning Universal Controllers with Transformers." ICLR 2022.** arXiv:2203.11931.
    A transformer policy conditioned on morphology is pre-trained across many bodies, then transfers zero-shot or fine-tunes quickly. It supports pre-training a shape-conditioned catcher policy and fine-tuning per printed shape.

16. **A. Gupta, S. Savarese, S. Ganguli, L. Fei-Fei. "Embodied intelligence via learning and evolution." *Nature Communications* 12:5721, 2021.** DOI 10.1038/s41467-021-25874-z. arXiv:2102.02202.
    DERL: asynchronous tournament evolution of morphology with RL inner loops at scale. A reference for evolution-plus-RL outer loops and their compute cost.

17. **K. Fay, D. A. Djapri, A. Zorin, J. Clinton, A. El Lahib, H. Su, M. T. Tolley, S. Yi, X. Wang. "House of Dextra: Cross-embodied Co-design for Dexterous Hands." ICLR 2026 (per arXiv).** arXiv:2512.03743.
    A morphology-conditioned policy evaluates many generated hand designs, and the pipeline goes from design to fabricated, deployed hand in under 24 h. A recent, practical demonstration of Stage C's architecture with real fabrication.

18. **J. S. Bhatia, H. Jackson, Y. Tian, J. Xu, W. Matusik. "Evolution Gym: A Large-Scale Benchmark for Evolving Soft Robots." NeurIPS 2021.** arXiv:2201.09863. https://evolutiongym.github.io
    Voxel-based soft robots with co-evolution baselines (design optimization plus RL). Good for voxel genotypes and baselines. Its 2D mass-spring physics is not transferable to our setting.

19. **T.-H. J. Wang, J. Zheng, P. Ma, Y. Du, B. Kim, A. Spielberg, J. Tenenbaum, C. Gan, D. Rus. "DiffuseBot: Breeding Soft Robots With Physics-Augmented Generative Diffusion Models." NeurIPS 2023.** arXiv:2311.17053.
    Diffusion-model shape generation combined with differentiable-sim co-design of body and control. Shows the generative-prior route to co-design. Soft-body physics differs from ours.

20. **X. Pan, A. Garg, A. Anandkumar, Y. Zhu. "Emergent Hand Morphology and Control from Optimizing Robust Grasps of Diverse Objects." ICRA 2021.** DOI 10.1109/ICRA48506.2021.9562092. arXiv:2012.12209.
    A Bayesian-optimization-based method co-optimizes hand morphology and grasping over diverse objects. A precedent for BO in the outer design loop with learned control inside.

21. **Y. Zhang, Y. Xie, T. Sun, F. Iida. "Co-design is powerful and not free." arXiv:2510.08368, 2025.**
    Finds that joint body-control optimization helps most when the body is poorly suited to the task, and that controller-only optimization often matches it otherwise. An important reality check on expected Stage C gains.

22. **A. Newatia, S. Yang, H. Zhong, R. Antonova. "Structural Affinity: An Algorithm for Coherent Cage-Based Shape Design." arXiv:2610.23173, 2026.**
    A two-cage, mean-value-coordinate regularizer that gives smoother cage deformations with fewer self-intersections, tested on robot co-design. Directly useful if you pick FFD/cage (Section 2.2). Very recent and not peer reviewed.

23. **Y. Wang et al. "Embodied Co-Design for Rapidly Evolving Agents: Taxonomy, Frontiers, and Challenges." arXiv:2512.04770, 2025.**
    A survey and taxonomy of co-design methods. It notes that accurate differentiable contact models are still limited and that hybrid gradient/RL methods are an emerging trend. Use it for orientation.

### 6.3 Shape representations, topology optimization and geometry tooling

24. **J. J. Park, P. Florence, J. Straub, R. Newcombe, S. Lovegrove. "DeepSDF: Learning Continuous Signed Distance Functions for Shape Representation." CVPR 2019.** arXiv:1901.05103.
    A latent-conditioned neural SDF of a shape class, trained as an auto-decoder. The basis for a catcher latent space in Stage B/C.

25. **Y.-C. Cheng, H.-Y. Lee, S. Tulyakov, A. Schwing, L.-Y. Gui. "SDFusion: Multimodal 3D Shape Completion, Reconstruction, and Generation." CVPR 2023.** arXiv:2212.04493. Code: https://github.com/yccyenchicheng/SDFusion
    An SDF autoencoder plus latent diffusion. Relevant if a generative prior over SDF catchers becomes worthwhile. Probably overkill without a large corpus.

26. **E. Remelli et al. "MeshSDF: Differentiable Iso-Surface Extraction." NeurIPS 2020.** arXiv:2006.03997.
    Makes mesh-surface samples differentiable with respect to a deep SDF despite marching cubes, and demonstrates physics-driven shape optimization. Needed only if you differentiate a physics objective through SDF-to-mesh conversion.

27. **A. Chandrasekhar, K. Suresh. "TOuNN: Topology Optimization using Neural Networks." *Struct. Multidisc. Optim.* 63(3):1135-1149, 2021.** DOI 10.1007/s00158-020-02748-4.
    A coordinate network represents the SIMP density field, so the design is mesh-independent and sensitivities come from autodiff. Borrow the representation, not the elastostatic objective.

28. **J. Zehnder, Y. Li, S. Coros, B. Thomaszewski. "NTopo: Mesh-free Topology Optimization using Implicit Neural Representations." NeurIPS 2021.** arXiv:2102.10782.
    Neural density and displacement fields for mesh-free TO that match mesh-based solvers. Same lesson as TOuNN: neural fields are a compact free-form representation.

29. **M. Langelaar. "Topology optimization of 3D self-supporting structures for additive manufacturing." *Additive Manufacturing* 12(A):60-70, 2016.** DOI 10.1016/j.addma.2016.06.010.
    A layer-wise filter that turns a design into a self-supporting printable geometry inside the optimization loop. Use it as the overhang projection in Stage B.

30. **T. W. Sederberg, S. R. Parry. "Free-Form Deformation of Solid Geometric Models." *SIGGRAPH Comput. Graph.* 20(4):151-160, 1986.** DOI 10.1145/15886.15903.
    The original FFD lattice method. The representation in Section 2.2.

31. **T. Ju, S. Schaefer, J. Warren. "Mean value coordinates for closed triangular meshes." *ACM Trans. Graph.* 24(3):561-566, 2005.** DOI 10.1145/1073204.1073229.
    Smooth generalized barycentric coordinates for cage-based deformation, as used by DiffHand-style co-design.

32. **X. Wei, M. Liu, Z. Ling, H. Su. "Approximate Convex Decomposition for 3D Meshes with Collision-Aware Concavity and Tree Search" (CoACD). *ACM Trans. Graph.* 41(4), 2022 (SIGGRAPH).** arXiv:2205.02961. Code: https://github.com/SarahWeiii/CoACD (`pip install coacd`)
    Collision-aware convex decomposition with fewer parts. The option to benchmark against box tiles in MJX.

33. **Crashworthiness topology optimization (context only).** Example: the Struct. Multidisc. Optim. paper extending difference-based equivalent static loads to SIMP, https://link.springer.com/article/10.1007/s00158-022-03309-7 (2022). Authors and title not recorded here: **(unverified details)**.
    Cited only to support the point that TO for transient, contact-dominated objectives relies on equivalent-static-load methods or heuristics because sensitivities are unavailable. Read the abstract before citing it formally.

### 6.4 Optimizers

34. **N. Hansen. "The CMA Evolution Strategy: A Tutorial." arXiv:1604.00772, 2016 (rev. 2023).**
    The reference for CMA-ES parameter defaults and learning-rate scaling with dimension (Section 3.1).

35. **R. Ros, N. Hansen. "A Simple Modification in CMA-ES Achieving Linear Time and Space Complexity." PPSN X, LNCS 5199:296-305, 2008.** DOI 10.1007/978-3-540-87700-4_30.
    sep-CMA-ES: a diagonal covariance with a faster learning rate that beats full CMA-ES above about 100 dims even on Rosenbrock. The default choice for 100-1000-dim shape fields.

36. **D. Eriksson, M. Pearce, J. Gardner, R. Turner, M. Poloczek. "Scalable Global Optimization via Local Bayesian Optimization" (TuRBO). NeurIPS 2019.** arXiv:1910.01739. Code: https://github.com/uber-research/TuRBO
    Trust-region BO for high-dimensional problems with thousands of evaluations. A strong alternative to CMA-ES for Stage A.

37. **A. Tripp, E. Daxberger, J. M. Hernández-Lobato. "Sample-Efficient Optimization in the Latent Space of Deep Generative Models via Weighted Retraining." NeurIPS 2020.** arXiv:2006.09191.
    Retraining the generative model with higher weight on high-scoring samples makes latent-space optimization much more efficient. The recipe for optimizing in a learned catcher latent.

38. **J.-B. Mouret, J. Clune. "Illuminating search spaces by mapping elites." arXiv:1504.04909, 2015.**
    MAP-Elites, an archive of the best solution per feature cell. The basis of the QD archive for diverse catcher shortlists.

39. **M. C. Fontaine, J. Togelius, S. Nikolaidis, A. K. Hoover. "Covariance Matrix Adaptation for the Rapid Illumination of Behavior Space" (CMA-ME). GECCO 2020, pp. 94-102.** DOI 10.1145/3377930.3390232. arXiv:1912.02400.
    Combines CMA-ES emitters with a MAP-Elites archive and reports more than double the QD performance of MAP-Elites. The recommended QD algorithm, implemented in pyribs (B. Tjanaka et al., "pyribs: A Bare-Bones Python Library for Quality Diversity Optimization," GECCO 2023, https://github.com/icaros-usc/pyribs).

40. **R. T. Lange. "evosax: JAX-based Evolution Strategies." arXiv:2212.04180, 2022.** https://github.com/RobertTLange/evosax
    JAX-native CMA-ES, sep-CMA-ES and others with jit/vmap support. Fits Stage C, where shape evaluation runs inside MJX.

### 6.5 Differentiable simulation and contact gradients

41. **H. J. T. Suh, M. Simchowitz, K. Zhang, R. Tedrake. "Do Differentiable Simulators Give Better Policy Gradients?" ICML 2022, PMLR 162:20668-20696.** arXiv:2202.00817.
    Shows that stiffness and discontinuities make first-order gradients biased or high-variance, and proposes an α-order blend. The main reason not to optimize catch success through MJX gradients.

42. **H. J. T. Suh, T. Pang, R. Tedrake. "Bundled Gradients through Contact via Randomized Smoothing." *IEEE RA-L* 7(2), 2022.** DOI 10.1109/LRA.2022.3146931. arXiv:2109.05143.
    Randomized-smoothing gradients converge better than exact gradients through contact. The recommended way to get usable gradients for local refinement.

43. **R. Antonova, J. Yang, K. M. Jatavallabhula, J. Bohg. "Rethinking Optimization with Differentiable Simulation from a Global Perspective." CoRL 2022, PMLR 205:276-286.** arXiv:2207.00167.
    Shows that contact-rich landscapes are globally rugged and proposes BO with semi-local leaps. Supports zeroth-order or hybrid search for catcher shapes.

44. **R. Newbury, J. Collins, K. He, J. Pan, I. Posner, D. Howard, A. Cosgun. "A Review of Differentiable Simulators." arXiv:2407.05560, 2024 (accepted to IEEE Access).**
    A survey covering morphology optimization and the difficulty of differentiating contact. Background.

45. **X. Ye, X. Gao, K. Wu, Z. Pan, T. Komura. "SDRS: Shape-Differentiable Robot Simulator." arXiv:2412.19127, 2024.**
    Robots as unions of convex polyhedra, with separating-plane penalty contact that stays differentiable under large shape and topology changes. Relevant to the "union of convex pieces" idea if gradients with respect to geometry are ever needed.

46. **MuJoCo MJX documentation: "MuJoCo XLA (MJX)", feature parity and performance sections.** https://mujoco.readthedocs.io/en/stable/mjx.html (read in full for the relevant sections).
    The source for geom-type support (HFIELD supported, SDF not, BOX implemented as mesh), the convex-mesh vertex guidance, contact-pair performance tips, batched `mjx.Model` for domain randomization, and MJX-Warp's lack of autodiff.

### 6.6 Catching, capture physics and energy dissipation

47. **S. Abeyruwan et al. "Agile Catching with Whole-Body MPC and Blackbox Policy Learning." L4DC 2023, PMLR 211:851-863.** arXiv:2306.08205. https://sites.google.com/view/agile-catching
    A mobile manipulator with a **lacrosse head** catches balls in about 1 s, comparing MPC with zeroth-order (blackbox) policy learning. The closest system using a passive receptacle. They chose a pocketed net, not a rigid cup.

48. **S. Kim, A. Shukla, A. Billard. "Catching Objects in Flight." *IEEE Trans. Robotics* 30(5):1049-1065, 2014.** DOI 10.1109/TRO.2014.2316022.
    Learned dynamical-system catching of irregular objects on a 7-DOF KUKA LWR. A reference point for the control and perception side of catching.

49. **B. Bäuml, T. Wimböck, G. Hirzinger. "Kinematically Optimal Catching a Flying Ball with a Hand-Arm-System." IROS 2010.** https://elib.dlr.de/67146/
    Reports a catch rate above 80% on real hardware. A realistic ceiling reference for real-world catching with a good perception stack.

50. **B. Chen et al. "CushionCatch: A Compliant Catching Mechanism for Mobile Manipulators via Combined Optimization and Learning." arXiv:2409.14754, 2024 (rev. 2025).**
    Optimized catch pose plus learned cushioning motion reduces impact torque by 28.7%, with 98.70% sim and 92.59% real success. Evidence that motion-level cushioning matters a lot. Note that their mechanism is compliant.

51. **F. Tassi, J. Zhao, G. J. G. Lahr, L. Gava, M. Monforte, A. Glover, C. Bartolozzi, A. Ajoudani. "IMA-Catcher: An IMpact-Aware Nonprehensile Catching Framework based on Combined Optimization and Learning." IJRR 2025 (accepted).** arXiv:2506.20801.
    Matches robot velocity to the object's before impact, then dissipates energy with a learned post-catch controller. The control-side lever for bounce-outs (Section 4.1, item 1).

52. **R. R. Burridge, A. A. Rizzi, D. E. Koditschek. "Sequential Composition of Dynamically Dexterous Robot Behaviors." *IJRR* 18(6):534-555, 1999.** DOI 10.1177/02783649922066385.
    Funnel/basin-of-attraction composition, demonstrated by batting a thrown ball to rest on a paddle. The conceptual framing for "maximize the capture basin".

53. **J. Kober, J. Peters. "Policy Search for Motor Primitives in Robotics." *Machine Learning* 84(1-2):171-203, 2011.** DOI 10.1007/s10994-010-5223-6.
    Ball-in-a-cup learned on a real Barrett WAM. Shows that the motion side of cup capture is learnable; the cup shape is fixed.

54. **M. Bujarbaruah, T. Zheng, A. Shetty, M. Sehr, F. Borrelli. "Learning to Play Cup-and-Ball with Noisy Camera Observations." IEEE CASE 2020.** arXiv:2007.09562.
    A UR5e catches a ball in a kendama cup with an online catch-phase optimization under camera noise. Relevant to catching into a small rigid cup under perception noise.

55. **R. Cross. "Grip-slip behavior of a bouncing ball." *Am. J. Phys.* 70:1093, 2002.** Citation confirmed via Cross's Physics Today article; full text not read. Related pages: https://www.physics.usyd.edu.au/~cross/BOUNCE.htm
    Oblique bounces of tennis-type balls involve grip and slip, with spin and tangential restitution that depend on angle and incoming spin. The reason multi-bounce geometry needs sysid on the real ball and printed material.

56. **A. E. Hartl, B. N. Miller, A. P. Mazzoleni. "Dynamics of an Inelastic Gravitational Billiard with Rotation." arXiv:1105.4202, 2011.** Related DOI 10.1103/PhysRevE.87.032901 (Phys. Rev. E, **(unverified)** as the same paper).
    A ball with rotation and dissipation bouncing in parabolic, wedge and hyperbolic boundaries: the parabola gives stable periodic motion, the wedge chaotic motion. Supports preferring smooth focusing concavity over sharp wedges and baffles for predictable capture.

### 6.7 Software (verified links; not counted as papers)

- **Manifold / manifold3d:** guaranteed-manifold booleans, SDF level-set meshing, 3MF/glTF guidance. https://github.com/elalish/manifold · https://pypi.org/project/manifold3d/
- **OpenVDB:** K. Museth, "VDB: High-resolution sparse volumes with dynamic topology," *ACM TOG* 32(3):27, 2013, DOI 10.1145/2487228.2487235. Sparse narrow-band level sets, offsets, morphology.
- **Marching cubes:** W. E. Lorensen, H. E. Cline, *SIGGRAPH Comput. Graph.* 21(4):163-169, 1987. DOI commonly given as 10.1145/37402.37422; some sources list 37401.37422. Available as `skimage.measure.marching_cubes`.
- **CoACD:** https://github.com/SarahWeiii/CoACD
- **pyribs:** https://github.com/icaros-usc/pyribs · **evosax:** https://github.com/RobertTLange/evosax · **TuRBO:** https://github.com/uber-research/TuRBO
- **trimesh** (mesh I/O, components) and **libigl** (geometry processing, winding numbers, offsets): standard libraries. Their specific features were not re-verified for this report.
