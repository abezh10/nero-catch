# Related Work: Learned Ball Catching with Low-Cost Stereo Webcams and a Passive Rigid Catcher

*Literature review for the nero-catch project. Compiled 2026-11-25.*

**How this list was checked.** Every paper below was looked up on the web and its title, authors, year, and venue were matched against a primary or authoritative record (arXiv, publisher/DOI, proceedings such as PMLR/RSS, DBLP, or an institutional repository). For most entries only the abstract or metadata was read, not the full text. Claims of the form "the paper reports X" come from the abstract or the project page and were not re-derived. Where a venue or detail could not be confirmed it is marked **(unverified)**. Very recent arXiv preprints (2025-2026) have not been peer reviewed unless a venue is listed.

**Project recap (for reading the "Connection" notes).** A fixed-base 7-DOF AgileX Nero arm catches a hand-thrown ~67 mm / ~58 g ball in a passive, rigid, 3D-printed cup (ball restitution ~0.75, so bounce-outs are a main failure mode). Perception uses two 30 fps rolling-shutter USB webcams with 50-130 ms latency, a detector, and an EKF (ballistic + drag model). Control is a PPO policy trained in MuJoCo MJX/Brax with heavy domain randomization (DR). The catcher shape is optimized with CMA-ES over CadQuery CAD. In simulation the full-realism catch rate is 43%. Factor ablation shows unmodeled spin side-force (72.4% with no spin), latency (50% with a fixed 20 ms), and having only one camera (16.5%) are the dominant factors. A privileged critic did not help.

---

## 1. Paper list by theme

### 1.1 Robotic catching: classic and model-based systems

**[C1] U. Frese, B. Bäuml, S. Haidacher, G. Schreiber, I. Schäfer, M. Hähnle, G. Hirzinger. "Off-the-shelf vision for a robotic ball catcher." IEEE/RSJ IROS, 2001.**
Link: https://www.dlr.de/de/rm/downloads/roboter_und_systeme/hand/iros2001ball.pdf/@@download/file
*What:* A PC-based stereo system with two commodity cameras and frame grabbers tracks a thrown ball so a DLR lightweight arm can catch it. It reports about 3 cm triangulation precision and about 75 ms end-to-end latency. The flights last about 0.8-1.0 s over about 5 m.
*Connection:* This is the closest classic analog to our setup: commodity stereo, almost the same flight time and distance, and a similar latency budget. Use it as a historical baseline for "cheap cameras are enough," and compare our predicted-intercept error to their ~3 cm triangulation figure. **Difference:** they used a hand-designed catch planner, not a learned policy, and a different end effector. They also did not model rolling shutter or spin.

**[C2] B. Bäuml, T. Wimböck, G. Hirzinger. "Kinematically optimal catching a flying ball with a hand-arm-system." IEEE/RSJ IROS, 2010, pp. 2592-2599.**
Link: https://elib.dlr.de/67146/
*What:* A DLR LWR-III 7-DOF arm with a 12-DOF DLR-Hand-II catches balls. Catch configurations are chosen by kinematic optimization, and the system reports a catch rate above 80%.
*Connection:* This is the reference for "optimal catch point and time selection" on a redundant 7-DOF arm. Our policy has to discover the same thing implicitly through PPO. A scripted optimal-intercept baseline built on their formulation (choose the catch point along the predicted trajectory that minimizes joint motion or time) would be a strong non-learned comparison for the paper. **Difference:** they catch with an actuated hand, while we use a passive cup, so our tolerance to timing error is different.

**[C3] O. Birbach, U. Frese, B. Bäuml. "Realtime perception for catching a flying ball with a mobile humanoid." IEEE ICRA, 2011, pp. 5955-5962.**
Link: https://elib.dlr.de/74466/
*What:* This is the vision system for Rollin' Justin. A circle detector feeds a multiple-hypothesis tracker that uses trajectory priors, and IMU-based compensation removes camera ego-motion. Predictions were validated against marker-based ground truth.
*Connection:* Their detector-to-tracker architecture and their ground-truth validation protocol are directly reusable for our real-world tracker evaluation. Trajectory priors that prune hypotheses are a cheap way to reject false detections from low-cost webcams. A companion Humanoids 2011 paper from the same group reports catch rates above 80%.

**[C4] S. Kim, A. Shukla, A. Billard. "Catching Objects in Flight." IEEE Transactions on Robotics, 2014. DOI 10.1109/TRO.2014.2316022.**
Link: https://infoscience.epfl.ch/record/198748
*What:* Catching motions are learned from demonstrations and encoded as dynamical systems. The system catches irregular objects (a hammer, a racket, bottles) with a KUKA LWR 4+, and it was also tested on iCub in simulation.
*Connection:* This is the main learning-from-demonstration counterpoint to our RL approach, and their timing and coordination formulation is useful for reward shaping. The paper also handles object-orientation prediction, which we don't need for a sphere. **Difference:** they used motion-capture-grade sensing. They did not use low-cost cameras.

**[C5] K. Dong, K. Pereida, F. Shkurti, A. P. Schoellig. "Catch the Ball: Accurate High-Speed Motions for Mobile Manipulators via Inverse Dynamics Learning." IEEE/RSJ IROS, 2020, pp. 6718-6725.**
Link: https://arxiv.org/abs/2003.07489
*What:* Bi-level SQP/QP trajectory generation is combined with a learned inverse-dynamics model that improves high-speed tracking. The paper reports 85.33% catch success on a mobile manipulator and up to 79.1% lower tracking error.
*Connection:* Our "arm servo gains/delay" randomization is a crude stand-in for what they learn explicitly. If the real Nero tracks fast velocity commands poorly, a learned inverse-dynamics or residual model fitted from system-identification data is a proven fix. Their result also shows that tracking error, not only perception, limits catch rate.

**[C6] S. Abeyruwan, A. Bewley, N. M. Boffi, K. Choromanski, D. D'Ambrosio, D. Jain, P. Sanketi, A. Shankar, V. Sindhwani, S. Singh, J.-J. Slotine, S. Tu. "Agile Catching with Whole-Body MPC and Blackbox Policy Learning." L4DC 2023, PMLR 211:851-863.**
Link: https://arxiv.org/abs/2306.08205
*What:* The paper compares accelerated constrained trajectory-optimization MPC with zeroth-order (blackbox) RL for high-speed catching on hardware. It analyzes sample efficiency, sim-to-real transfer, robustness to distribution shift, and whole-body multimodality.
*Connection:* This is the closest "MPC vs. learned policy" study for catching, and it tells us which baselines reviewers will ask for. An MPC baseline that uses our EKF intercept would isolate how much of the 43% comes from the learned controller versus the estimator. Their discussion of hybrid approaches also motivates Idea 3.8 below.

**[C7] K. Su, S. Shen. "Catching a Flying Ball with a Vision-Based Quadrotor." International Symposium on Experimental Robotics (ISER), Tokyo, 2016 (Springer SPAR, 2017). DOI 10.1007/978-3-319-50115-4_48.**
Link: https://doi.org/10.1007/978-3-319-50115-4_48
*What:* An online monocular estimator recovers the 3D motion of a flying ball from noisy 2D observations on board a quadrotor, which then intercepts it. The authors describe this as the first mid-air interception of a flying ball by an aerial robot using only onboard sensors.
*Connection:* This is the drone-catching reference. It shows that 3D ball state can be recovered from monocular cues plus a ballistic prior, which is relevant to our "apparent size" depth cue and to our severe one-camera degradation (16.5%). Their estimator is a template for a better monocular fallback when one camera loses the ball.

### 1.2 Robotic catching: learning-based (RL, legged, dexterous, drones)

**[C8] B. Forrai, T. Miki, D. Gehrig, M. Hutter, D. Scaramuzza. "Event-based Agile Object Catching with a Quadrupedal Robot." IEEE ICRA, 2023, pp. 12177-12183.**
Link: https://arxiv.org/abs/2303.17479 (code: github.com/uzh-rpg/event-based_object_catching_anymal)
*What:* An ANYmal quadruped with a net catches objects thrown at up to 15 m/s from 4 m, using an event camera. The pipeline runs at 100 Hz on a Jetson Orin and reports an 83% success rate.
*Connection:* The throw distance (4 m) is the same as ours. It is the clearest evidence of what low-latency sensing buys, which matters because latency is our second-largest loss. It uses a passive catcher (a net), like our cup. **Difference:** they use an expensive event camera, while we use $30 webcams, and the comparison makes a strong motivation paragraph for our paper.

**[C9] F. Lan, S. Wang, Y. Zhang, H. Xu, O. Oseni, Z. Zhang, Y. Gao, T. Zhang. "DexCatch: Learning to Catch Arbitrary Objects with Dexterous Hands." CoRL 2024, PMLR 270:2965-2981.**
Link: https://arxiv.org/abs/2310.08809 (project: dexcatch.github.io)
*What:* Stability-Constrained RL (SCRL) for catching diverse objects with dexterous hands. The paper reports 73% success across 45 scenarios and zero-shot generalization to unseen objects, with results mainly in simulation.
*Connection:* Their "stability constraint" (the object must stay in the hand after contact) is the dexterous analog of our bounce-out problem. Their reward and constraint design for post-contact retention can be adapted to a passive cup, for example by penalizing ball kinetic energy relative to the cup after first contact.

**[C10] Y. Zhang, T. Liang, Z. Chen, Y. Ze, H. Xu. "Catch It! Learning to Catch in Flight with Mobile Dexterous Hands." arXiv:2409.10319, 2024 (official code lists ICRA 2025).**
Link: https://arxiv.org/abs/2409.10319 (project: mobile-dex-catch.github.io)
*What:* Two-stage RL trains a whole-body catching policy for a mobile base, an arm, and a dexterous hand in simulation, and deploys it zero-shot on the real robot with onboard sensing.
*Connection:* This is the closest recent "RL policy in massively parallel sim → real catching" system, and it is the main baseline to position against. Their staged curriculum (reach first, then catch) is a candidate fix if our PPO plateaus. **Difference:** they have a dexterous hand and more DOFs, but no passive-catcher co-design and no explicit low-cost-camera noise model.

**[C11] S. Kim, J. Cho, K.-W. Lee, S.-C. Lim. "Pixel2Catch: Multi-Agent Sim-to-Real Transfer for Agile Manipulation with a Single RGB Camera." IEEE Robotics and Automation Letters 11(8):9287-9294, 2026.**
Link: https://arxiv.org/abs/2602.22733
*What:* An arm and a multi-finger hand catch a thrown object. Motion is inferred from pixel-level cues in a single RGB camera instead of an explicit 3D position estimate, the policy is trained with heterogeneous multi-agent RL (arm and hand as separate agents), and it transfers sim-to-real.
*Connection:* This is the most direct prior work on "cheap RGB camera + RL catching." Its "skip explicit 3D estimation" philosophy is the opposite of our EKF-centered design and a natural comparison point for Idea 3.2 (end-to-end tracking). Also note that one camera nearly collapses our pipeline (16.5%), while they succeed with one. Their pixel-space formulation may be more robust to calibration error, which is worth testing.

### 1.3 Passive end effectors, soft/compliant catching, and bounce-out

**[S1] S. S. M. Salehian, M. Khoramshahi, A. Billard. "A Dynamical System Approach for Softly Catching a Flying Object: Theory and Experiment." IEEE Transactions on Robotics, 2016. DOI 10.1109/TRO.2016.2536749.**
Link: https://infoscience.epfl.ch/record/217007
*What:* An LPV dynamical-system controller intercepts the object and then moves with it for a while, so relative velocity at contact is reduced ("soft catching"). It was validated on objects that produce elastic contacts.
*Connection:* This is the canonical formulation of the velocity-matching behavior we want the policy to learn with a rigid cup (Idea 3.6). Their analysis of matching the object's velocity at interception gives a principled shaping term: penalize relative normal velocity at first contact. **Difference:** their compliance comes from the controller acting with an actuated hand, while ours must come from arm kinematics alone, with a rigid cup and joint velocity limits.

**[S2] J. Zhao, G. J. G. Lahr, F. Tassi, A. Santopaolo, E. De Momi, A. Ajoudani. "Impact-Friendly Object Catching at Non-Zero Velocity Based on Combined Optimization and Learning." IEEE/RSJ IROS, 2023.**
Link: https://arxiv.org/abs/2209.12563
*What:* A constrained QP reduces robot-object relative velocity before contact. Kernelized movement primitives from human demonstrations shape the motion near the catch point. Learned human variable stiffness in a Cartesian impedance controller absorbs post-impact force so the object does not bounce away.
*Connection:* This addresses our bounce-out failure mode explicitly. The pre-impact velocity-matching QP can serve as a teacher or reward shaper, and the post-impact phase suggests a short "give" motion after contact. **Difference:** they catch non-prehensilely and have torque or impedance control, while the Nero takes joint-velocity targets.

**[S3] B. Chen, K. Fan, Q. Yang, Y. Cheng, H. Liu, K. Dong, C. Xia, L. Han, B. Liang. "CushionCatch: A Compliant Catching Mechanism for Mobile Manipulators via Combined Optimization and Learning." arXiv:2409.14754, 2024 (v4 2025; venue not listed).**
Link: https://arxiv.org/abs/2409.14754
*What:* A capture planner, an LSTM trained on human demonstrations, and a post-catch planner produce cushioned catches on a mobile manipulator. The paper reports 98.7% success in simulation, 92.59% in the real world, and a 28.7% reduction in impact torque.
*Connection:* This is more evidence that explicit "cushioning" motion measurably reduces impact. Their impact-torque metric is a good secondary metric to report alongside catch rate, since it also matters for protecting the Nero's ~1 kg-payload-class joints.

**[S4] K. Ploeger, M. Lutter, J. Peters. "High Acceleration Reinforcement Learning for Real-World Juggling with Binary Rewards." CoRL 2020, PMLR 155:642-653.**
Link: https://arxiv.org/abs/2010.13483 (project: sites.google.com/view/jugglingbot)
*What:* A Barrett WAM learns two-ball juggling on the real robot from about 56 minutes of experience and a binary reward, and then juggles for up to 33 minutes (about 4,500 catches). The paper notes that its **funnel-shaped end effector passively compensates for minor differences in ball trajectories**. Balls are tracked with OptiTrack.
*Connection:* This is the strongest prior example of a passive, rigid, funnel or cup catcher combined with learned high-acceleration control on a 7-DOF arm. It supports our design choice and the "aim tolerance" argument for co-design. They also note that the funnel occludes the ball, which our camera placement should take into account.

**[S5] M. Bujarbaruah, T. Zheng, A. Shetty, M. Sehr, F. Borrelli. "Learning to Play Cup-and-Ball with Noisy Camera Observations." IEEE CASE, 2020.**
Link: https://arxiv.org/abs/2007.09562
*What:* A UR5e catches a ball in a kendama cup, using an online convex optimization with noisy RealSense position feedback. The support of the camera noise distribution is learned iteratively to robustify the catch, and the paper shows that catch probability increases as the learned support approaches the true one.
*Connection:* This one combines a passive cup, noisy low-cost sensing, and a robust catch formulation, which matches our setting conceptually. Their idea of learning the noise support and planning robustly against it is a good complement to the cup's aim tolerance (Idea 3.3). **Difference:** the ball falls slowly from a tether, while ours flies freely for 0.6-1.0 s.

### 1.4 Flying-object trajectory prediction: drag, spin/Magnus, estimators, latency

**[T1] A. M. Nathan. "The effect of spin on the flight of a baseball." American Journal of Physics 76(2):119-124, 2008. Preprint: A. M. Nathan, J. Hopkins, L. Chong, H. Kaczmarski, arXiv:physics/0605041.**
Link: https://arxiv.org/abs/physics/0605041
*What:* Measures lift (Magnus) on spinning baseballs with a pitching machine and high-speed motion capture over about 5 m of flight, at 50-110 mph and 1,500-4,500 rpm.
*Connection:* This provides the physical model form for our spin randomization and for an augmented EKF: lift coefficient as a function of spin parameter S = rω/v, with lift perpendicular to both velocity and spin axis. Use it, together with tennis-ball data from Mehta 1985 (supplementary list), to check that our randomized side-force range is physically plausible for a hand throw. Too large a range would inflate the "spin" loss.

**[T2] J. Tebbe, L. Klamt, Y. Gao, A. Zell. "Spin Detection in Robotic Table Tennis." IEEE ICRA, 2020, pp. 9694-9700. DOI 10.1109/ICRA40945.2020.9196536.**
Link: https://arxiv.org/abs/1905.07967
*What:* Compares three spin-estimation methods. Two use a 380 Hz camera to observe the ball's logo. The third fits the Magnus force to the observed trajectory with an EKF tracking position and velocity, and the authors found it the most accurate.
*Connection:* **Most directly relevant to our biggest loss.** It shows that spin can be inferred from trajectory curvature alone, without seeing the ball rotate, which is the only option at 30 fps. This is the starting point for Idea 3.1. **Difference:** their camera rate is much higher. The open question for us is whether curvature can be estimated early enough from about 20-30 noisy 30 fps observations to move the cup in time.

**[T3] T. Gossard, J. Tebbe, A. Ziegler, A. Zell. "SpinDOE: A ball spin estimation method for table tennis robot." arXiv:2303.03879, 2023 (linked DOI indicates IEEE/RSJ IROS 2023).**
Link: https://arxiv.org/abs/2303.03879
*What:* Dotted balls, CNN dot detection, and geometric hashing give orientation estimates from which spin is computed (up to 175 rps with a 350 fps camera). The paper also releases a dataset of trajectories with position and spin.
*Connection:* Mostly a contrast: direct spin observation needs high frame rates and marked balls, which we lack. **Use:** their open trajectory-plus-spin dataset could pre-train or validate a learned spin-aware predictor (Idea 3.1/3.2) before we collect our own data. Table-tennis-ball aerodynamics differ from a tennis ball's, so this only helps with pre-training and pipeline validation.

**[T4] J. Achterhold, P. Tobuschat, H. Ma, D. Büchler, M. Muehlebach, J. Stueckler. "Black-Box vs. Gray-Box: A Case Study on Learning Table Tennis Ball Trajectory Prediction with Spin and Impacts." L4DC 2023, PMLR 211:878-890.**
Link: https://arxiv.org/abs/2305.15189
*What:* A gray-box filter and predictor (physical drag + Magnus model in an EKF, with several components learned from data) outperforms black-box neural predictors. Initializing spin from launcher parameters with a network improves long-horizon prediction over estimating spin from positions alone.
*Connection:* **The key methodological template for Idea 3.1.** Keep our EKF structure, add spin or side-acceleration states, and learn the uncertain parts (aerodynamic coefficients, spin prior) from data. Their spin-prior finding suggests a learned prior from the early throw phase (for example, from the thrower's arm motion or the first few frames) could help. That prior is not available for free in our hand-throw setting, which is an open problem.

**[T5] D. B. D'Ambrosio et al. (27 authors). "Achieving Human Level Competitive Robot Table Tennis." arXiv:2408.03906, 2024.**
Link: https://arxiv.org/abs/2408.03906
*What:* A hierarchical system of RL-trained low-level skills and a high-level skill selector, trained in simulation and transferred zero-shot. It runs on an ABB arm on gantries and won 13 of 29 matches against humans.
*Connection:* This is the state of the art for "RL in sim + realistic ball physics + zero-shot transfer" on a fast ball task. Their sim-to-real engineering (ball dynamics modeling, latency handling, iterative real-data refinement) is a checklist for our transfer step. They use high-end, high-frame-rate perception, which makes our low-cost-camera claim a clear differentiator.

**[T6] O. Birbach, U. Frese. "Estimation and prediction of multiple flying balls using Probability Hypothesis Density filtering." IEEE/RSJ IROS, 2011, pp. 3426-3433. DOI 10.1109/IROS.2011.6094622.**
Link: https://doi.org/10.1109/IROS.2011.6094622
*What:* A Gaussian-mixture PHD filter fed by a circle detector tracks and predicts multiple balls without explicit data association. A learned prior favors detections that lead to catchable trajectories.
*Connection:* The "catchability prior" is a cheap, transferable trick for rejecting webcam false positives (heads, lamps, round objects) before they corrupt the EKF. The multi-target handling also covers multiple balls or a ball near the thrower's hand.

**[T7] Y. Bar-Shalom. "Update with out-of-sequence measurements in tracking: exact solution." IEEE Transactions on Aerospace and Electronic Systems 38(3):769-777, 2002. DOI 10.1109/TAES.2002.1039398.**
Link: https://doi.org/10.1109/TAES.2002.1039398
*What:* Derives the exact Kalman update for measurements that arrive late or out of order relative to the filter time.
*Connection:* Our two unsynchronized webcams have 50-130 ms variable latency, so each camera's measurements arrive with different lags. Proper out-of-sequence (OOSM) updates, rather than processing measurements at arrival time, are the principled fix and fit directly into Idea 3.7 (timing-aware perception). Latency is our second-largest loss.

**[T8] G. Revach, N. Shlezinger, X. Ni, A. López Escoriza, R. J. G. van Sloun, Y. C. Eldar. "KalmanNet: Neural Network Aided Kalman Filtering for Partially Known Dynamics." IEEE Transactions on Signal Processing 70:1532-1547, 2022.**
Link: https://arxiv.org/abs/2107.10043
*What:* An RNN replaces the Kalman gain computation while the filter structure stays the same. It is robust when the model is only partially known (model mismatch) and it handles nonlinearities.
*Connection:* Our spin side-force is a textbook case of partially known dynamics. KalmanNet is a natural, interpretable middle ground between the hand-tuned EKF and a black-box learned estimator (Ideas 3.1/3.2), and it is easy to train in JAX on simulated trajectories with ground truth.

### 1.5 Vision for fast objects: event cameras, rolling shutter, small-object detection

**[V1] G. Gallego, T. Delbruck, G. Orchard, C. Bartolozzi, B. Taba, A. Censi, S. Leutenegger, A. Davison, J. Conradt, K. Daniilidis, D. Scaramuzza. "Event-based Vision: A Survey." IEEE TPAMI 44(1):154-180, 2022 (accepted 2020).**
Link: https://arxiv.org/abs/1904.08405
*What:* Covers how event cameras work and their advantages (microsecond latency, high dynamic range, little motion blur), along with algorithms and applications.
*Connection:* This is the reference for the "what if we upgraded sensors" discussion. Our ablation shows that 60/120 fps barely help (42%/46%) while latency matters (50% at fixed 20 ms). That suggests **latency, not frame rate, is the sensor property to buy**, and latency is where event cameras excel. This is an evidence-based argument for the paper.

**[V2] D. Falanga, K. Kleber, D. Scaramuzza. "Dynamic obstacle avoidance for quadrotors with event cameras." Science Robotics 5(40):eaaz9712, 2020.**
Link: https://doi.org/10.1126/scirobotics.aaz9712
*What:* A quadrotor detects and dodges objects thrown at it, using event-stream timing to separate dynamic objects from static ones, with very low perception latency. The experiments reach relative speeds of up to 10 m/s.
*Connection:* This is the "inverse" of catching (avoid instead of intercept) at comparable speeds, and it quantifies how latency limits feasible reaction. Their latency analysis can be used to derive the theoretical latency budget for our ~0.6-1.0 s flights and the Nero's measured joint speed limits.

**[V3] O. Ait-Aider, N. Andreff, J.-M. Lavest, P. Martinet. "Simultaneous Object Pose and Velocity Computation Using a Single View from a Rolling Shutter Camera." ECCV 2006 (Part II), pp. 56-68. DOI 10.1007/11744047_5.**
Link: https://hal.archives-ouvertes.fr/hal-00095087
*What:* Exploits rolling-shutter distortion, where rows are exposed at different times, to estimate the pose and velocity of a fast-moving object from a single image.
*Connection:* Our webcams are rolling-shutter, so a fast ball is captured at row-dependent times, which adds a systematic timing error of up to the frame readout time (tens of ms). Assigning each detection a row-corrected timestamp (detection row × line time) is an essentially free improvement for the EKF and belongs in Idea 3.7. In principle the distortion also carries velocity information.

**[V4] Y.-C. Huang, I-N. Liao, C.-H. Chen, T.-U. İk, W.-C. Peng. "TrackNet: A Deep Learning Network for Tracking High-speed and Tiny Objects in Sports Applications." IEEE AVSS, 2019.**
Link: https://arxiv.org/abs/1907.03698
*What:* A heatmap network over several consecutive frames detects tiny, motion-blurred balls in consumer broadcast video (tennis, badminton).
*Connection:* Consumer-camera motion blur and small apparent size at 4 m are exactly our detector's problems. A multi-frame heatmap detector of the TrackNet type is a candidate upgrade, and our "perfect detector" ablation (49% vs. 43%) bounds how much any detector upgrade can buy: about 6 points.

### 1.6 Sim-to-real RL: domain randomization, privileged information, system identification, adaptation

**[R1] X. B. Peng, M. Andrychowicz, W. Zaremba, P. Abbeel. "Sim-to-Real Transfer of Robotic Control with Dynamics Randomization." IEEE ICRA, 2018. DOI 10.1109/ICRA.2018.8460528.**
Link: https://arxiv.org/abs/1710.06537
*What:* Randomizing simulator dynamics during training gives arm-pushing policies that keep their performance on a real robot and are robust to calibration error. The policies are recurrent, so they can adapt implicitly.
*Connection:* This is the foundational reference for our dynamics and latency randomization. Their finding that **memory (an LSTM) helps under randomized dynamics** suggests giving our policy a recurrent core or a longer action and observation history, which may let it infer spin or latency from context (see Idea 3.2).

**[R2] L. Pinto, M. Andrychowicz, P. Welinder, W. Zaremba, P. Abbeel. "Asymmetric Actor Critic for Image-Based Robot Learning." RSS XIV, 2018. DOI 10.15607/RSS.2018.XIV.008.**
Link: https://arxiv.org/abs/1710.06542
*What:* The critic sees full simulator state while the actor sees only observations, which speeds up training of image-based policies that transfer with DR.
*Connection:* This is the method we tried (a privileged critic, which fell from 43% to 38%). See [R3] for a likely theoretical reason. Practically, the asymmetric critic helps most during *training from scratch*, while we fine-tuned an already converged policy. The critic switch may have perturbed advantage estimates late in training, which is a fair point to make in the paper.

**[R3] A. Baisero, C. Amato. "Unbiased Asymmetric Reinforcement Learning under Partial Observability." AAMAS 2022, pp. 44-52.**
Link: https://arxiv.org/abs/2105.11674
*What:* Shows that the standard asymmetric actor-critic (a state-based critic for a history-based policy) can be biased under partial observability. It proposes an unbiased variant whose critic conditions on both history and state.
*Connection:* **Directly explains a plausible failure mode of our privileged-critic experiment.** Spin is unobservable to the actor early in flight, so V(state) is not a valid baseline for the actor's information state. Retrying with a history-and-state critic V(h, s) is a cheap, principled follow-up, and it can be reported as a negative-then-corrected result.

**[R4] J. Lee, J. Hwangbo, L. Wellhausen, V. Koltun, M. Hutter. "Learning quadrupedal locomotion over challenging terrain." Science Robotics 5(47):eabc5986, 2020.**
Link: https://arxiv.org/abs/2010.11251
*What:* A teacher policy with privileged terrain and contact information is trained with RL, and a proprioceptive student is then distilled from it. This is the canonical privileged teacher-student sim-to-real pipeline.
*Connection:* This is the template for Idea 3.5. Our ideal-sensing policy (94.5%) is effectively a ready-made teacher, and the student would receive tracker estimates with realistic noise. The follow-up by Miki et al. 2022 (supplementary list) adds a belief encoder that learns *when to distrust noisy perception*, which is directly relevant to dropouts and detector noise.

**[R5] L. Weihs, U. Jain, I.-J. Liu, J. Salvador, S. Lazebnik, A. Kembhavi, A. Schwing. "Bridging the Imitation Gap by Adaptive Insubordination." NeurIPS 2021.**
Link: https://arxiv.org/abs/2007.12173
*What:* When the teacher has information the student cannot infer, pure imitation fails (the "imitation gap"). ADVISOR adaptively weights imitation versus RL losses per state.
*Connection:* **Critical caveat for Idea 3.5.** A perfect-information teacher moves toward where a spinning ball *will* curve before the student can possibly know it. Naive DAgger would teach the student to guess. ADVISOR-style mixing, or a teacher restricted to "estimator-achievable" information, is needed, and measuring this gap on our task would itself be a contribution.

**[R6] A. Kumar, Z. Fu, D. Pathak, J. Malik. "RMA: Rapid Motor Adaptation for Legged Robots." RSS XVII, 2021. DOI 10.15607/RSS.2021.XVII.011.**
Link: https://arxiv.org/abs/2107.04034
*What:* A base policy is conditioned on an extrinsics latent that encodes the environment parameters. An adaptation module estimates that latent online from state-action history and runs asynchronously at a lower rate.
*Connection:* We can apply this to *per-throw* latent parameters such as spin side-acceleration, drag, and latency. A history-based module infers a latent "throw signature" from the first N tracker updates, and the policy conditions on it. This is the policy-side alternative to the estimator-side fix in Idea 3.1, and the two can be compared.

**[R7] J. Hwangbo, J. Lee, A. Dosovitskiy, D. Bellicoso, V. Tsounis, V. Koltun, M. Hutter. "Learning agile and dynamic motor skills for legged robots." Science Robotics 4(26):eaau5872, 2019.**
Link: https://arxiv.org/abs/1901.08652
*What:* An "actuator network" learned from real data models joint dynamics inside the simulator, and policies trained with it transfer to ANYmal.
*Connection:* We already have system-identification data for the Nero's joint speed limits. Fitting a small actuator net (from command history to realized joint velocity) and putting it in MJX is the data-driven replacement for our hand-chosen "servo gains/delay" randomization. It would narrow the arm gap before hardware tests.

**[R8] E. Kaufmann, L. Bauersfeld, A. Loquercio, M. Müller, V. Koltun, D. Scaramuzza. "Champion-level drone racing using deep reinforcement learning." Nature 620:982-987, 2023.**
Link: https://doi.org/10.1038/s41586-023-06419-4
*What:* The Swift drone policy is trained in simulation augmented with **data-driven residual models of both perception and dynamics** estimated from real flights, and it beat human world champions.
*Connection:* **The best template for our real-to-sim step (Idea 3.8).** Record real throws, fit residual models of the detector and tracker error (bias, noise as a function of range or speed, dropout statistics, latency distribution) and of the arm, put them in MJX, and fine-tune. This replaces our hand-chosen perception randomization ranges with measured ones.

**[R9] G. Ji, J. Mun, H. Kim, J. Hwangbo. "Concurrent Training of a Control Policy and a State Estimator for Dynamic and Robust Legged Locomotion." IEEE RA-L 7(2), 2022. DOI 10.1109/LRA.2022.3151396.**
Link: https://arxiv.org/abs/2202.05481
*What:* A learned state estimator (base velocity, foot height, contact probability) is trained concurrently with the RL policy, which consumes its outputs, and the pair transfers to a real quadruped.
*Connection:* **The closest precedent for Idea 3.2 (estimator-policy co-training).** Replace or augment the EKF with a network supervised on the true ball state (including spin) while the policy trains on its outputs. **Difference:** their estimator infers robot state from proprioception, while ours infers an external projectile's state from delayed, noisy camera detections. That is a different and arguably harder observability problem.

### 1.7 Agile RL in massively parallel simulation

**[P1] N. Rudin, D. Hoeller, P. Reist, M. Hutter. "Learning to Walk in Minutes Using Massively Parallel Deep Reinforcement Learning." CoRL 2021, PMLR 164.**
Link: https://arxiv.org/abs/2109.11978
*What:* Thousands of parallel GPU environments with PPO train locomotion in minutes. The paper also gives practical guidance on batch size, curriculum, and handling resets and time-outs.
*Connection:* This is the methodological reference for our 4096-env PPO setup. Their recommendations on very large batches and on correct bootstrapping at time-outs apply directly, since a catch episode ends either at catch or failure (terminal) or at a time limit (truncated).

**[P2] C. D. Freeman, E. Frey, A. Raichuk, S. Girgin, I. Mordatch, O. Bachem. "Brax - A Differentiable Physics Engine for Large Scale Rigid Body Simulation." NeurIPS 2021 Datasets & Benchmarks.**
Link: https://arxiv.org/abs/2106.13281
*What:* A JAX rigid-body simulator and RL training library that reaches millions of steps per second on one accelerator.
*Connection:* This is our training stack. Because the pipeline is differentiable JAX, gradients through the EKF or estimator (Idea 3.2) and through parametric catcher geometry (Idea 3.3) are possible, with the caveat that gradients through stiff ball contact are unreliable.

**[P3] K. Zakka, B. Tabanpour, Q. Liao, M. Haiderbhai, S. Holt, J. Y. Luo, A. Allshire, E. Frey, K. Sreenath, L. A. Kahrs, C. Sferrazza, Y. Tassa, P. Abbeel. "MuJoCo Playground." arXiv:2502.08844, 2025 (demo paper at RSS 2025).**
Link: https://arxiv.org/abs/2502.08844 (code: github.com/google-deepmind/mujoco_playground)
*What:* An open-source MJX-based framework for sim-to-real RL. It provides state- and vision-based policies deployed on six robot platforms in under eight weeks.
*Connection:* This is the closest stack to ours (MJX + Brax PPO). Its manipulation environments and DR utilities are a reference implementation, and using them as the citation for our infrastructure makes results easier to reproduce. A catching environment does not appear to be included, and contributing ours would add community value.

### 1.8 Co-design of morphology, tools, and passive end effectors with control

**[D1] S. Ha, S. Coros, A. Alspach, J. Kim, K. Yamane. "Computational co-optimization of design parameters and motion trajectories for robotic systems." International Journal of Robotics Research 37(13-14):1521-1536, 2018.**
Link: https://doi.org/10.1177/0278364918771172
*What:* Robot design parameters (link lengths, actuator placement) and motion trajectories are optimized jointly. The method is validated on simulated robots and two physical quadrupeds.
*Connection:* This is the trajectory-optimization formulation of co-design, which is what our "scripted IK catch test + CMA-ES" approximates. It shows how to keep the motion side differentiable or optimized instead of fixed, which is the step from our current pipeline to Idea 3.3.

**[D2] C. Schaff, D. Yunis, A. Chakrabarti, M. R. Walter. "Jointly Learning to Construct and Control Agents using Deep Reinforcement Learning." IEEE ICRA, 2019, pp. 9798-9805.**
Link: https://arxiv.org/abs/1801.01432 (project: home.ttic.edu/~cbschaff/nlimb)
*What:* Keeps a *distribution* over designs and trains one design-conditioned RL policy across it, shifting the distribution toward high-reward designs.
*Connection:* **The core mechanism for "design-in-the-loop RL" with our cup.** Condition the PPO policy on catcher parameters, sample designs per environment across the 4096 parallel envs, and update the design distribution (CMA-ES is a natural choice) from policy returns. This replaces the scripted IK proxy with the actual learned controller (Idea 3.3).

**[D3] K. S. Luck, H. Ben Amor, R. Calandra. "Data-efficient Co-Adaptation of Morphology and Behaviour with Deep Reinforcement Learning." CoRL 2019, PMLR 100:854-869.**
Link: https://arxiv.org/abs/1911.06832
*What:* Uses previously trained policies and Q-functions to estimate the performance of new candidate morphologies, so far fewer design prototypes are needed.
*Connection:* Each full PPO retrain per cup design is expensive, so using a design-conditioned critic as a surrogate fitness for CMA-ES candidates is the data-efficient version of Idea 3.3. It also offers a principled way to rank designs before 3D printing.

**[D4] T. Chen, Z. He, M. Ciocarlie. "Hardware as Policy: Mechanical and Computational Co-Optimization using Deep Reinforcement Learning." CoRL 2020, PMLR 155.**
Link: https://arxiv.org/abs/2008.04460 (project: roamlab.github.io/hwasp)
*What:* Treats hardware parameters as a differentiable "mechanical policy" inside the RL computation graph, optimizes them jointly with control, and builds a physical prototype (an underactuated hand).
*Connection:* This suggests treating cup geometry parameters as part of the policy parameters in our JAX graph. It is feasible for smooth parameters such as lip angle or depth, but not for contact-heavy outcomes where gradients are poor. It is also a good precedent for validating a co-designed part physically, as we plan with 3D prints.

**[D5] H. Ha, S. Agrawal, S. Song. "Fit2Form: 3D Generative Model for Robot Gripper Form Design." CoRL 2020, PMLR 155:176-187.**
Link: https://arxiv.org/abs/2011.06498 (project: fit2form.cs.columbia.edu)
*What:* A fitness network predicts grasp success, stability, and robustness for TSDF-represented finger shapes and supervises a 3D generative model that produces task-specific gripper fingers.
*Connection:* This is the learned-surrogate route to passive end-effector shape design. A fitness network trained on our CMA-ES evaluation history (cup parameters to catch rate at 1.5-3 cm aim error) could replace expensive simulations. TSDF and voxel representations also make a **single connected solid** constraint easy to check (connected-component count), which addresses our floating-piece lesson.

**[D6] M. Li, R. Antonova, D. Sadigh, J. Bohg. "Learning Tool Morphology for Contact-Rich Manipulation Tasks with Differentiable Simulation." IEEE ICRA, 2023, pp. 1859-1865.**
Link: https://arxiv.org/abs/2211.02201
*What:* Tool shapes are optimized end to end through differentiable physics, using only a task-performance objective. Robustness comes from randomizing task variations, and the designed tools are validated on real robots.
*Connection:* "Robust morphology through randomizing task variations" is exactly our aim-tolerance objective (score designs over a distribution of aim errors, not at perfect aim). Their results support our choice to optimize the cup at 1.5-3 cm aim error. **Difference:** they rely on differentiable contact, while ball-cup bounce is stiff and discontinuous, so gradient-free CMA-ES remains appropriate for us.

**[D7] Z. Liu, S. Tian, M. Guo, C. K. Liu, J. Wu. "Learning to Design and Use Tools for Robotic Manipulation." CoRL 2023, PMLR 229:887-905.**
Link: https://arxiv.org/abs/2311.00754 (project: robotic-tool-design.github.io)
*What:* A *designer policy* outputs a tool design conditioned on the task, and a *design-conditioned controller* uses that tool. Both are trained with RL.
*Connection:* This is the most modern RL co-design formulation for manipulation tools and the main baseline for Idea 3.3. **Difference and novelty for us:** their tools are for quasi-static manipulation, while ours is a passive catcher for a high-speed, bouncing projectile. We also add a manufacturability constraint and an aim-tolerance objective.

### 1.9 Evaluation methodology

**[E1] A. Kadian, J. Truong, A. Gokaslan, A. Clegg, E. Wijmans, S. Lee, M. Savva, S. Chernova, D. Batra. "Sim2Real Predictivity: Does Evaluation in Simulation Predict Real-World Performance?" IEEE RA-L, 2020. DOI 10.1109/LRA.2020.3013848.**
Link: https://arxiv.org/abs/1912.06321
*What:* Introduces the Sim-vs-Real Correlation Coefficient (SRCC), which measures whether rankings in simulation match rankings on a real robot. It shows that agents exploit simulator flaws, and that tuning the simulator raised SRCC from 0.18 to 0.844.
*Connection:* **The evaluation framing for Idea 3.4.** Our factor-ablation table predicts which fixes matter. Measuring SRCC between the simulated factor ablations and real-world counterparts (for example, real catch rate with one versus two cameras, or with added artificial latency) would validate the diagnosis protocol itself. The "agents exploit simulator flaws" finding also echoes our floating-piece catcher lesson.

---

### 1.10 Supplementary verified references (one line each)

These were verified but are less central. They are listed for completeness and for citing in specific places.

- **B. M. Hove, J.-J. E. Slotine.** "Experiments in robotic catching." *American Control Conference*, 1991, pp. 380-385. https://web.mit.edu/nsl/www/abstracts/robotcatch-abst.html. An early real-time vision-plus-trajectory-matching catcher, useful for history.
- **M. Riley, C. G. Atkeson.** "Robot Catching: Towards Engaging Human-Humanoid Interaction." *Autonomous Robots* 12(1):119-128, 2002. https://dblp.uni-trier.de/rec/journals/arobots/RileyA02.html. Humanoid catching with a dynamical-systems and movement-primitive approach.
- **J. Kober, M. Glisson, M. Mistry.** "Playing Catch and Juggling with a Humanoid Robot." *IEEE-RAS Humanoids*, 2012, pp. 875-881. https://www.ias.informatik.tu-darmstadt.de/publications/Kober_Humanoids_2012.pdf. An animatronic humanoid with an external camera and a Kalman filter for arrival prediction.
- **R. Ritz, M. W. Müller, M. Hehn, R. D'Andrea.** "Cooperative quadrocopter ball throwing and catching." *IEEE/RSJ IROS*, 2012, pp. 4972-4978. https://dblp1.uni-trier.de/rec/conf/iros/RitzMHD12.html. Several drones catch with an elastic net (a passive, compliant catcher).
- **P. Cigliano, V. Lippiello, F. Ruggiero, B. Siciliano.** "Robotic Ball Catching with an Eye-in-Hand Single-Camera System." *IEEE Trans. Control Systems Technology* 23(5):1657-1671, 2015. https://www.iris.unina.it/handle/11588/613511. A single moving camera; relevant as a monocular fallback.
- **X. Huang, Z. Li, Y. Xiang, Y. Ni, Y. Chi, Y. Li, L. Yang, X. B. Peng, K. Sreenath.** "Creating a Dynamic Quadrupedal Robotic Goalkeeper with Reinforcement Learning." *IEEE/RSJ IROS*, 2023. https://arxiv.org/abs/2210.04435. Hierarchical RL interception on a Mini Cheetah, 87.5% real interception rate.
- **W. Hu, F. Acero, E. Triantafyllidis, Z. Liu, Z. Li.** "Modular Neural Network Policies for Learning In-Flight Object Catching with a Robot Hand-Arm System." *IEEE/RSJ IROS*, 2023. https://arxiv.org/abs/2312.13987. Supervised trajectory prediction plus RL reach, grasp, and coordination modules.
- **G. Pei, M. Zhang, X. Chen, J. Wu, J. Qi, P. Zhou.** "Learning a Kinodynamic Trajectory Manifold for Impact-Aware Compliant Catching of Fast-Moving Objects." arXiv:2605.28462, 2026 (preprint). https://arxiv.org/abs/2605.28462. RL-collected catches are distilled into a trajectory manifold, with compliant tracking near contact. Very recent and closely related to Idea 3.6; read before claiming novelty.
- **J. Glover, L. P. Kaelbling.** "Tracking the spin on a ping pong ball with the quaternion Bingham filter." *IEEE ICRA*, 2014, pp. 4133-4140. https://doi.org/10.1109/ICRA.2014.6907460. Direct spin tracking from high-speed video of the logo; not feasible at 30 fps.
- **S. Gomez-Gonzalez, S. Prokudin, B. Schölkopf, J. Peters.** "Real Time Trajectory Prediction Using Deep Conditional Generative Models." *IEEE RA-L* 5(2):970-976, 2020. https://arxiv.org/abs/1909.03895. A learned probabilistic trajectory predictor that beats an LSTM and a physics model in table tennis.
- **K. Mülling, J. Kober, J. Peters.** "A biomimetic approach to robot table tennis." *Adaptive Behavior* 19(5):359-376, 2011. https://doi.org/10.1177/1059712311419378. Hitting-point and timing selection on a 7-DOF WAM.
- **S. Abeyruwan, D. D'Ambrosio, A. Singh, A. Shankar, P. Sanketi** (and co-authors). "i-Sim2Real: Reinforcement Learning of Robotic Policies in Tight Human-Robot Interaction Loops." *CoRL* 2022, PMLR 205. https://arxiv.org/abs/2207.06572. Iterates between sim training and real deployment with a fitted human-behavior model, which suits our real throw distribution.
- **R. D. Mehta.** "Aerodynamics of Sports Balls." *Annual Review of Fluid Mechanics* 17:151-189, 1985. https://ntrs.nasa.gov/citations/19850049027. The classic review of drag and lift of sports balls (tennis-ball aerodynamics are covered in Mehta's later work); use it to set randomization ranges.
- **T. Haarnoja, A. Ajay, S. Levine, P. Abbeel.** "Backprop KF: Learning Discriminative Deterministic State Estimators." *NeurIPS* 2016. https://arxiv.org/abs/1605.07148. Trains a Kalman filter end to end as a computation graph, the precedent for Idea 3.2.
- **J. Tobin, R. Fong, A. Ray, J. Schneider, W. Zaremba, P. Abbeel.** "Domain Randomization for Transferring Deep Neural Networks from Simulation to the Real World." *IEEE/RSJ IROS*, 2017. https://arxiv.org/abs/1703.06907. The origin of visual domain randomization.
- **D. Chen, B. Zhou, V. Koltun, P. Krähenbühl.** "Learning by Cheating." *CoRL* 2019, PMLR 100:66-75. https://arxiv.org/abs/1912.12294. A privileged teacher distilled into a vision student.
- **W. Yu, J. Tan, C. K. Liu, G. Turk.** "Preparing for the Unknown: Learning a Universal Policy with Online System Identification." *RSS* 2017. https://arxiv.org/abs/1702.02453. Universal policy plus online system identification (an alternative to RMA [R6]).
- **T. Miki, J. Lee, J. Hwangbo, L. Wellhausen, V. Koltun, M. Hutter.** "Learning robust perceptive locomotion for quadrupedal robots in the wild." *Science Robotics* 7(62), 2022. https://arxiv.org/abs/2201.08117. A belief encoder learns when to trust noisy exteroception, relevant to detector dropouts.
- **S. Ramstedt, C. Pal.** "Real-Time Reinforcement Learning." *NeurIPS* 2019. https://arxiv.org/abs/1911.04448. Formalizes action and observation delay in MDPs, relevant to the latency loss.
- **V. Makoviychuk et al.** "Isaac Gym: High Performance GPU-Based Physics Simulation For Robot Learning." *NeurIPS 2021 Datasets & Benchmarks*. https://arxiv.org/abs/2108.10470.
- **J. Schulman, F. Wolski, P. Dhariwal, A. Radford, O. Klimov.** "Proximal Policy Optimization Algorithms." arXiv:1707.06347, 2017. https://arxiv.org/abs/1707.06347.
- **M. Andrychowicz et al.** "What Matters In On-Policy Reinforcement Learning? A Large-Scale Empirical Study." arXiv:2006.05990; published at *ICLR* 2021 as "What Matters for On-Policy Deep Actor-Critic Methods? A Large-Scale Study." https://arxiv.org/abs/2006.05990. A model for systematic, large-scale ablation (Idea 3.4).
- **J. Xu, T. Chen, L. Zlokapa, M. Foshey, W. Matusik, S. Sueda, P. Agrawal.** "An End-to-End Differentiable Framework for Contact-Aware Robot Design." *RSS* 2021. https://arxiv.org/abs/2107.07501. Differentiable co-design with contact; a gradient-based alternative to CMA-ES.
- **D. Ha.** "Reinforcement Learning for Improving Agent Design." arXiv:1810.03779, 2018 (NeurIPS 2018 Deep RL Workshop; a journal version in *Artificial Life* 2019 is **unverified**). https://arxiv.org/abs/1810.03779.
- **N. Hansen.** "The CMA Evolution Strategy: A Tutorial." arXiv:1604.00772, 2016 (rev. 2023). https://arxiv.org/abs/1604.00772. The reference for our catcher optimizer.

---

## 2. Gap analysis: what this project does that existing work does not

Prior catching systems tend to fall into one of three groups:

- **(i) Expensive, fast perception with engineered control.** DLR [C1-C3], EPFL [C4], event cameras [C8], OptiTrack [S4], and 180-380 Hz table-tennis rigs [T2, T5].
- **(ii) Learned control with idealized or near-ideal perception.** DexCatch [C9], Catch It! [C10], Hu et al. 2023.
- **(iii) Co-design studies with quasi-static or non-projectile tasks.** [D1-D7].

As far as this review found, no published work combines the following:

1. **Commodity 30 fps rolling-shutter webcams with 50-130 ms latency feeding a learned RL catch policy that transfers sim-to-real.** Frese et al. 2001 [C1] used commodity cameras with a hand-designed planner, and Pixel2Catch [C11] uses a single RGB camera but focuses on pixel-space inputs and a dexterous hand. Neither models webcam-specific effects (rolling shutter, variable USB latency, unsynchronized stereo) in the training simulator.
2. **A passive, rigid catcher on a fixed-base arm, with an explicit bounce-out model.** Passive catchers appear in [C8] (net), [S4] (funnel), [S5] (kendama cup), and Ritz et al. 2012 (net). However, nets are compliant and the funnel juggler had near-perfect tracking. A *rigid* cup with a high-restitution ball (e ≈ 0.75) and noisy perception makes "aim tolerance" and "soft catch kinematics" first-class problems. Prior soft-catching work [S1-S3] relies on actuated hands or impedance control rather than a rigid passive cup.
3. **Catcher shape optimization scored at realistic aim error, with manufacturability.** Tool and gripper co-design [D5-D7] optimizes grasp or manipulation success. None, as far as we found, optimizes a catcher's capture basin against a *distribution of aim errors* that comes from the perception and control stack. None reports a buildability failure (a detached floating piece accepted by the simulator) or adds connectivity constraints to the loop.
4. **Massively parallel RL with a full perception-model stack inside the simulator.** The stack includes camera pose and calibration error, detector noise and dropouts, variable latency, an EKF in the loop, ball drag, and spin side-force. Most massively parallel RL work ([P1-P3], [C10]) randomizes dynamics and adds simple observation noise. Swift [R8] is the closest, since it fits perception residuals, but it is for drones.
5. **A quantitative factor-ablation diagnosis of the perception-to-catch gap.** Examples from our table: spin −29 points, one camera −27 points, latency −7 points, frame rate ≈ 0. Papers usually report component ablations of their *method*. We found no catching paper that attributes the gap between ideal and realistic sensing to individual physical factors. The finding that **frame rate barely matters while latency and stereo matter a lot** is counter-intuitive and useful for low-cost system design.
6. **Spin treated as the dominant error for hand-thrown, tennis-sized balls at low frame rates.** Spin estimation is well developed in table tennis [T2-T4], with high frame rates, small and light balls, and very high spin. For hand throws of a heavier ball, spin is smaller but still decisive in our simulation. Whether it is *observable* from 20-30 noisy webcam detections before the catch deadline is an open question.

**Caveats (to stay honest).** The 43% figure is simulation-only, and the spin loss depends on the randomized spin range. Before claiming spin is the main real-world problem, the range has to be justified against measured hand-throw spin rates (from high-speed phone video of seam rotation) and aerodynamic data [T1]. The sim-to-real gap itself may reorder the factors, which is why Idea 3.4 includes real-world validation.

---

## 3. Research-paper-worthy new approaches

Each idea lists its hypothesis, method, demonstrating experiment, expected contribution, building blocks, and an honest novelty assessment. Ideas 3.1, 3.3, and 3.4 are the strongest stand-alone papers, and 3.2/3.5 and 3.6/3.7 pair naturally.

### 3.1 Spin-aware estimation: augmented-state EKF / IMM / gray-box learned estimator at 30 fps

- **Hypothesis.** A substantial part of the 43% → 72.4% gap (no spin) can be recovered by an estimator that models a persistent lateral (Magnus-like) acceleration, rather than treating it as white process noise. Most of the benefit comes from correct *uncertainty* (the policy hedges) rather than from early, precise spin estimates.
- **Method.** Three variants, compared in our MJX pipeline:
  - **(a) Augmented-state EKF.** State [p, v, a_side] with a_side modeled as a Singer or random-walk acceleration, or a physical Magnus state [p, v, ω] with C_L(S) taken from [T1] and Mehta.
  - **(b) An IMM filter** mixing a ballistic+drag model and a spin model.
  - **(c) A gray-box estimator** following [T4] (EKF structure, learned aerodynamic residual and spin prior), or KalmanNet [T8].

  All variants output a mean, a covariance, and a predicted intercept to the policy (same interface). Run an observability analysis: Fisher information about a_side as a function of the number of 30 fps stereo frames and the noise level.
- **Experiment.** Use the full diagnosis protocol. Report catch rate at full realism, the "ideal sensing" ceiling, and the "no spin" upper bound for each estimator. Also report intercept-error vs. time-to-catch curves, and calibration of the predicted covariance (NEES). Key plot: catch rate vs. spin magnitude for each estimator. On the real robot, test throws with deliberate side-spin against throws without it.
- **Expected contribution.** The first systematic study of spin observability and its value for catching at webcam frame rates, plus a drop-in estimator. Possibly a negative result ("spin is not observable early enough at 30 fps, but uncertainty-aware hedging plus cup aim tolerance recovers X points"), which is also publishable.
- **Builds on.** [T2] Tebbe 2020 (Magnus fit in EKF), [T4] Achterhold 2023 (gray-box), [T8] KalmanNet, [T1] Nathan 2008, [C3]/[T6] DLR trackers.
- **Novelty.** Magnus-in-EKF is **well covered** in table tennis. The novelty lies in the regime (30 fps rolling shutter, a hand-thrown 58 g ball, a short catch deadline), the observability analysis, and evaluation by *closed-loop catch rate* under factor ablation rather than prediction RMSE.

### 3.2 Estimator-policy co-training / learned end-to-end tracking

- **Hypothesis.** A learned recurrent estimator, trained jointly with the policy on timestamped raw detections, outperforms a hand-designed EKF (even the augmented one from Idea 3.1). It learns (i) per-throw latent dynamics such as spin and drag, (ii) camera-specific bias such as calibration error and rolling-shutter timing, and (iii) task-relevant uncertainty, meaning which errors matter for catching.
- **Method.** Inputs are per-camera 2D detections (pixel u, v, apparent radius, detection confidence, capture timestamp, arrival timestamp) and the robot state. A GRU or transformer estimator is trained with (1) a supervised loss on true ball state, spin, and future positions (privileged in sim), plus (2) the PPO loss flowing into its latent, as in [R9]. Ablations: EKF-only, EKF + learned residual, learned-only, and learned with an EKF prior input. Optional: a pixel-space policy input as in [C11].
- **Experiment.** The same diagnosis protocol. The interesting question is *which factors the learned estimator absorbs*: whether it closes the camera-calibration gap (43% → 47.5%) and the latency gap, not only spin. Test out-of-distribution: train on a latency range and evaluate outside it, and train with calibration error σ and test with 2σ. On the real arm, compare with the EKF on identical recorded throws (replay detections offline for estimator-only metrics).
- **Expected contribution.** Evidence of when learned tracking beats model-based tracking for dynamic interception with low-cost sensors, and a characterization of failure (overfitting to simulated noise models).
- **Builds on.** [R9] Ji 2022, Backprop KF (supplementary), [T8] KalmanNet, [R6] RMA, [C11] Pixel2Catch, [R1] Peng 2018 (memory under DR).
- **Novelty.** **Moderate.** Concurrent estimator training is known in locomotion. Applying it to an external projectile with a realistic camera model, and doing the per-factor absorption analysis, is new as far as we found. Risk: the learned estimator overfits the simulated noise model, which is mitigated by Idea 3.8.

### 3.3 Passive catcher co-design with the learned policy (design-in-the-loop RL, aim tolerance, buildability)

- **Hypothesis.** A cup optimized against the *actual error distribution of the learned perception+policy stack* (anisotropic, speed-dependent, with timing errors) is better than one optimized with a scripted IK at isotropic 1.5-3 cm aim error. In particular, it trades depth for lip shape or retention differently. Co-adapting the policy and the cup gives a larger improvement than either alone.
- **Method.**
  1. Use a design-conditioned policy π(a | o, θ_cup), sampling θ_cup per environment across the 4096 envs from a CMA-ES search distribution, as in [D2] Schaff.
  2. Fitness is the policy's catch rate, or a critic-based surrogate as in [D3] Luck.
  3. Add constraints: **single connected solid** (CadQuery solid count = 1 and a voxel connected-component check), minimum wall thickness, FDM overhang angle, mass and inertia limits from the ~1 kg payload, and tool-flange clearance.
  4. Add an objective term that rewards a large *capture basin*: success rate integrated over the error distribution measured from policy rollouts (refreshed every K iterations).
  5. Validate by 3D printing the top three designs.
- **Experiment.**
  - (i) Scripted-IK-optimized cup vs. policy-in-the-loop-optimized cup, both evaluated with the final policy.
  - (ii) Sequential (design, then train) vs. joint co-adaptation.
  - (iii) Catch rate vs. aim-error-tolerance curves.
  - (iv) A real-world catch rate for the printed winners.
  - Report how often unconstrained CMA-ES proposes non-buildable geometry. Our floating-piece lesson is a quantifiable example of simulator exploitation, which echoes [E1].
- **Expected contribution.** The first co-design of a passive catcher for a high-restitution projectile under realistic perception error, with an explicit manufacturability constraint in the loop.
- **Builds on.** [D2] Schaff 2019, [D3] Luck 2019, [D6] Li 2023 (robustness via task randomization), [D7] Liu 2023, [D5] Fit2Form (fitness surrogate), [D1] Ha 2018, [S4] Ploeger (funnel tolerance), Hansen (CMA-ES).
- **Novelty.** **Good.** Co-design is established, but passive catchers for bouncing projectiles, aim-tolerance objectives from a learned stack, and buildability constraints have not been combined, as far as this search found.

### 3.4 Factor-ablation diagnosis as an evaluation methodology (sim and real)

- **Hypothesis.** A systematic, interaction-aware attribution of the ideal-to-realistic performance gap to physical factors predicts which hardware or software investments pay off. It also predicts real-world ordering (validated by real ablations).
- **Method.**
  1. Formalize the current protocol, including both directions: "remove one factor from full realism" (what we have) and "add one factor to ideal" (missing). Those differ when factors interact; for example, the single-factor gains do not sum to the 94.5 − 43 = 51.5 point gap.
  2. Compute **Shapley-value attributions** over factor subsets. With about 8 factors, 2^8 = 256 configurations is cheap in MJX.
  3. Separate *test-time* ablation (same policy) from *train-and-test* ablation (retrained policy), because a policy trained under a factor may already compensate for it.
  4. Report confidence intervals: at roughly 1,000+ episodes per configuration, the binomial standard error is about 1.6 points, so differences of 1-2 points such as 43.8% vs. 43% are not significant.
- **Experiment.**
  - Full Shapley table in simulation.
  - A cost-benefit chart (catch-rate gain per $ for 60/120 fps cameras vs. a hardware-triggered sync cable vs. a third camera vs. a better detector).
  - **Real-world validation:** reproduce three or four ablations on hardware (single vs. dual camera, artificially added latency, deliberately perturbed calibration) and compute the rank correlation with simulation predictions, in the style of the SRCC metric of [E1].
- **Expected contribution.** An evaluation methodology and a reusable "perception budget" analysis for dynamic manipulation. The counter-intuitive findings are a strong hook: frame rate doesn't matter, while stereo and latency do.
- **Builds on.** [E1] Kadian 2020, Andrychowicz 2021 (large-scale ablation), [V1] (sensor trade-offs), [R8] (residual-model validation).
- **Novelty.** **Moderate as a method** (ablations and Shapley attributions are known in ML). It is **new and useful as an applied sim-to-real diagnostic for catching and other dynamic tasks**. It is strongest as a section of the main paper or a workshop paper, and becomes a full paper if the real-world validation holds.

### 3.5 Teacher-student distillation from a perfect-information policy for low-cost perception

- **Hypothesis.** Distilling the ideal-sensing policy (94.5%) into a student with realistic perception beats PPO-from-scratch on the student (43%) *only* if the imitation gap is handled. Naive DAgger hurts on throws where the teacher's actions depend on information the student cannot yet infer (spin).
- **Method.**
  1. Teacher: the existing ideal-sensing policy, plus a "partially privileged" teacher that sees true spin but noisy position, and the reverse.
  2. Student: a recurrent policy on tracker outputs.
  3. Training variants: (i) DAgger, (ii) DAgger + PPO fine-tune, (iii) ADVISOR-style adaptive weighting [R5], and (iv) a student with a belief encoder as in Miki 2022.
  4. Also retry the privileged critic with the *unbiased* history-and-state critic [R3], since the earlier failure may be a bias issue rather than a dead end.
- **Experiment.** Catch rate per method under full realism. Imitation-gap measurement: the KL divergence between teacher and student actions as a function of time-to-catch. It should be large early in flight for spinning throws and shrink as the curvature becomes observable. Learning curves in GPU-hours.
- **Expected contribution.** A quantitative account of the imitation gap in perception-limited dynamic tasks, and practical guidance on what to privilege in the teacher.
- **Builds on.** [R4] Lee 2020, Learning by Cheating, Miki 2022, [R5] Weihs 2021, [R2] Pinto 2018, [R3] Baisero & Amato 2022.
- **Novelty.** Teacher-student is **well covered** in general. The specific contribution is the imitation-gap analysis for a time-critical interception task, plus the negative/positive result on asymmetric critics. It is best combined with Idea 3.2 in one paper.

### 3.6 Learned "soft catch" kinematics to prevent bounce-outs in a rigid passive cup

- **Hypothesis.** With a rigid cup and e ≈ 0.75, most bounce-outs come from high relative normal velocity at first contact and from poor contact location. A policy rewarded for velocity matching (moving the cup along the ball's path at contact) and a brief post-contact deceleration ("give") reduces bounce-outs substantially, within the Nero's joint-speed limits. Combined with cup geometry (inward-angled lip, internal ribs, or a spiral floor that converts normal into tangential velocity), it beats either change alone.
- **Method.**
  - Reward terms: relative normal velocity at first contact, ball kinetic energy relative to the cup at +50/+100 ms after contact, and number of contacts before settling.
  - Optionally a teacher from a QP velocity-matching planner [S2].
  - Analyze the achievable velocity matching given the measured joint speed and acceleration limits. Report the fraction of the catch envelope where meaningful matching is kinematically possible.
  - Verify simulated restitution and friction against drop tests of the real ball on the printed material. MuJoCo soft-contact parameters may not reproduce e = 0.75 for a rigid cup, and this needs explicit calibration.
- **Experiment.** Bounce-out rate and catch rate with and without the soft-catch reward, crossed with two to three cup designs (a 2×3 factorial, linking to Idea 3.3). Real-world high-speed phone video (240 fps) of contact events to verify the bounce mechanism.
- **Expected contribution.** The first study of learned compliant catching *without* mechanical or control compliance (purely kinematic, with a rigid passive catcher), with a clear analysis of the limits imposed by arm speed.
- **Builds on.** [S1] Salehian 2016, [S2] Zhao 2023, [S3] CushionCatch, Pei 2026 (supplementary; check closely for overlap), [C9] DexCatch (retention constraint), [S4] Ploeger (funnel).
- **Novelty.** Soft catching is **well studied with compliant hands and impedance control**. Rigid passive cup plus velocity-controlled arm plus learned policy is a new combination. Check Pei et al. 2026 carefully, since it is the closest recent work.

### 3.7 Timing-aware low-cost stereo: rolling-shutter row timestamps, unsynchronized cameras, OOSM fusion, online latency estimation

- **Hypothesis.** A large part of the latency and calibration losses comes from *wrong timestamps* (USB jitter, rolling-shutter row delay, unsynchronized cameras) rather than from latency itself. Fixing timestamping recovers several points cheaply.
- **Method.**
  - Per-detection capture time = frame start + row index × line time (calibrated with a blinking-LED or phone-stopwatch test).
  - Treat each camera's detection as a separate asynchronous measurement fused with OOSM updates [T7] instead of synchronous triangulation.
  - Online latency estimation from cross-correlating commanded and observed arm motion, or from an LED on the end effector.
  - Simulate all of this in MJX: per-row timing, per-camera offset, and jitter.
- **Experiment.** Repeat the latency and calibration factor rows of the diagnosis table with and without timing-aware fusion. On the real system, compare intercept-prediction error on recorded throws (estimator replay), then catch rate.
- **Expected contribution.** A practical, low-cost recipe. Probably best as a strong section of the main paper or a systems paper, rather than a stand-alone research contribution.
- **Builds on.** [V3] Ait-Aider 2006, [T7] Bar-Shalom 2002, [C1] Frese 2001, Ramstedt & Pal 2019.
- **Novelty.** The components are **well known** individually, so the value is in the integration and its measured effect on catching.

### 3.8 Real-to-sim residual perception and actuator models for low-cost catching

- **Hypothesis.** Hand-chosen DR ranges are both too wide (they waste capacity, which may explain why "arm without variation" is about the same as with it) and wrong in shape. Fitting residual perception models (detection noise vs. range and speed, dropout vs. blur, latency distribution) and an actuator network from real data, then fine-tuning, gives a better real-world catch rate than broad DR.
- **Method.**
  1. Record about 200 real throws with both webcams, plus a third reference, for example a 240 fps phone with offline bundle-adjusted smoothing as pseudo-ground-truth.
  2. Fit the perception residuals, and fit an actuator net from system-identification logs [R7].
  3. Fine-tune the policy in MJX with these residuals, in the style of Swift [R8].
  4. Optionally iterate as in i-Sim2Real with a fitted model of the real throw distribution (speeds, release points, spin).
- **Experiment.** Real catch rate for: broad-DR policy vs. residual-model fine-tuned policy vs. both. Also report the real-world Kadian-style predictivity of the simulated diagnosis table before and after residual fitting.
- **Expected contribution.** A demonstration that real-to-sim fitting of a *low-cost* perception stack enables transfer, with a measured reduction in the sim-to-real gap.
- **Builds on.** [R8] Kaufmann 2023, [R7] Hwangbo 2019, i-Sim2Real, [E1] Kadian 2020.
- **Novelty.** **Moderate** (Swift did this for drones). It is new for catching with webcams, and it is necessary engineering anyway for the planned hardware phase.

### 3.9 Uncertainty-hedging intercept policies (catch probability under the predicted distribution)

- **Hypothesis.** When spin makes the trajectory uncertain, the optimal behavior is to position the cup to maximize the *probability of capture* given the predicted covariance and the cup's capture basin, and to commit late. A policy that receives a well-calibrated covariance learns this hedging, but the current EKF covariance is miscalibrated because spin is treated as white noise. Calibrated uncertainty plus the cup's capture basin gives better catch rates than a better mean estimate alone.
- **Method.**
  - Compare policies given (i) the mean only, (ii) the mean plus the EKF covariance, and (iii) the mean plus a calibrated covariance (from Idea 3.1/3.2, or a learned calibration).
  - Add a scripted chance-constrained baseline that maximizes ∫ P_capture(x | cup) N(x; μ, Σ) dx, using the capture basin measured in Idea 3.3.
- **Experiment.** Catch rate and "commit time" distributions, plus reliability diagrams for the predicted intercept covariance.
- **Expected contribution.** A clear link between estimator calibration, catcher capture basin, and policy behavior. It is a good unifying analysis for Ideas 3.1 and 3.3.
- **Builds on.** [S5] Bujarbaruah 2020 (robust catch under learned noise support), [T4], [C6] (MPC baselines), [D6].
- **Novelty.** **Moderate.** It works best as an analysis section that connects the estimator and co-design papers.

---

## 4. Reading-priority list (read these 8 first)

1. **Achterhold et al., L4DC 2023 [T4].** The gray-box EKF with learned spin and drag components is the most direct template for fixing our largest loss (spin) without discarding the EKF.
2. **Tebbe et al., ICRA 2020 [T2].** Shows that spin can be estimated from trajectory curvature alone (Magnus fit in the EKF), the only route available at 30 fps. Read it to calibrate how many observations it needs.
3. **Frese et al., IROS 2001 [C1].** The closest classic analog (commodity stereo, 0.8-1.0 s flights over ~5 m, ~75 ms latency). It sets the bar and frames the "low-cost" story historically.
4. **Kaufmann et al., Nature 2023 [R8].** The playbook for real-to-sim residual perception and dynamics models, which is the most likely path to making the 43% hold up on real hardware.
5. **Ji et al., RA-L 2022 [R9].** The practical recipe for estimator-policy co-training (Idea 3.2), already proven sim-to-real.
6. **Weihs et al., NeurIPS 2021 [R5]**, read together with **Baisero & Amato, AAMAS 2022 [R3]**. They explain why privileged critics or teachers can fail when the student cannot infer the privileged information (spin). Read before re-running teacher-student or asymmetric-critic experiments.
7. **Liu et al., CoRL 2023 [D7]**, plus **Schaff et al., ICRA 2019 [D2]**. The modern design-policy co-training formulation and the design-distribution trick needed to put the learned policy (not scripted IK) in the CMA-ES loop.
8. **Zhao et al., IROS 2023 [S2]** (with **Ploeger et al., CoRL 2020 [S4]** as a short companion). Velocity-matched, impact-friendly catching addresses bounce-out directly, and the Ploeger funnel juggler is the best precedent for a rigid passive catcher with learned control.

Honorable mentions: Forrai et al. 2023 [C8] (same 4 m throw distance, shows what low latency buys), Catch It! [C10] and Pixel2Catch [C11] (closest RL catching competitors), and Kadian et al. 2020 [E1] (the framing for the diagnosis methodology).
