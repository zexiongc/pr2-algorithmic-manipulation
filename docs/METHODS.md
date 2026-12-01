# Methodology

The system has three coupled loops: a staged task executive, asynchronous visual
estimation, and fast arm/gripper control. Planning uses a scratch MuJoCo state;
only dynamics and contact forces move the executing robot and object.

## 1. Observe and choose a grasp

Camera-z depth is unprojected with calibrated intrinsics and transformed into
world coordinates. Segmented visible surfaces from virtual views are fused and
voxel-filtered. Local PCA provides surface normals; normals are oriented relative
to an interior center proxy. Opposing patches yield finite grasp candidates.

For a contact with inward normal $n_i$, Coulomb friction requires

$$f_{n,i}=n_i^T f_i\geq0,\qquad
\|f_i-f_{n,i}n_i\|_2\leq\mu f_{n,i}.$$

An inscribed 16-sided polyhedral approximation makes the load-support problem
linear. For each sampled gravity orientation, solve

$$\begin{aligned}
\min_{f_i,\tau_i,s}\;&s\\
\text{s.t.}\;&\sum_i f_i+mg=0,\\
&\sum_i\big((r_i-c)\times f_i+\tau_i n_i\big)=0,\\
&f_i\in\widehat{\mathcal C}_i,\quad0\leq f_{n,i}\leq s,\\
&|\tau_i|\leq\mu_\tau f_{n,i},\quad s\leq8\ \mathrm N.
\end{aligned}$$

The contact model uses independent sliding/torsion bounds. Rank candidates by
worst required normal force over the sampled reorientation loads, with geometric
tie-breakers. IK and collision checks then reject task-infeasible candidates.
The jaw-force target has a 6 N minimum and a 2.5× analytical load margin,
subject to the 8 N budget. This is quasi-static load feasibility over sampled
candidates, rather than a globally optimal dynamic grasp.

## 2. Plan every movement in joint space

IK solves each desired hand **endpoint**, using damped least squares:

$$\Delta q=J^T(JJ^T+\lambda^2I)^{-1}e.$$

Bidirectional RRT grows trees from current and goal configurations, alternates
extensions and tries to connect the trees. Joint limits and sampled edge collision
checks apply to every connection. The carried-object geometry is placed in the
planner's scratch state using the latest observed hand-relative transform.
There are no Cartesian path constraints. A clear connection can yield two path
knots; it still passes through the Bi-RRT implementation and collision checks.

Checked shortcuts reduce the path. A time-scaled joint spline produces
$q_r(t),\dot q_r(t)$, with speed/acceleration limits and sampled spline collision
verification. A checked quintic edge interpolation is used when the spline
would cut an invalid corner. The collision checks are discretized, not a
continuous-time safety proof.

## 3. Track with MPC and inverse dynamics

At 100 Hz, optimize joint accelerations over $N=20$ steps of $h=0.01$ s:

$$q_{k+1}=q_k+h v_k+\tfrac12h^2 a_k,\qquad
v_{k+1}=v_k+h a_k.$$

The condensed quadratic program minimizes tracking error, acceleration and
changes of acceleration, with a terminal cost:

$$\min_{a_{0:N-1}}\sum_{k=0}^{N-1}
\left(\|q_k-q_{r,k}\|_Q^2+\|v_k-v_{r,k}\|_{Q_v}^2
+\|a_k\|_R^2+\|a_k-a_{k-1}\|_S^2\right)
+\|x_N-x_{r,N}\|_P^2.$$

Predictions enforce joint bounds, $|v|\leq1$ rad/s,
$|a|\leq8$ rad/s² and $|\tau|\leq150$ N·m, using

$$\tau_k=M_{aa}(q)(a_k-\hat d)+b_a(q,v).$$

The mass matrix and bias are frozen within a QP and refreshed at the next solve.
OSQP warm-starts successive problems. A disturbance estimate compensates slowly
varying acceleration mismatch. The first optimized acceleration is converted
to torques with refreshed dynamics at the 1 kHz simulation step. Solver or
constraint failure stops execution. This is local inverse-dynamics MPC, not a
full nonlinear contact or collision-avoidance MPC.

For the jaws, measured normal force drives a separate PI loop with damping,
actuator saturation and bounded integral state. Bilateral contact is required
before lifting; force-loss guards remain active during carrying.

## 4. Estimate attachment and monitor suspected slip

Let $T_{WH}$ be the measured hand pose and $T_{WO}$ the visual object pose. The
filter tracks the attachment $T_{HO}=T_{WH}^{-1}T_{WO}$, modeled as constant
under a no-slip grasp with process noise. The error state is six-dimensional:
relative translation and a small rotation vector.

$$P^- = P+Q\Delta t,\qquad
S=HP^-H^T+R,\qquad K=P^-H^TS^{-1}.$$

$$\delta\hat x=K\nu,\qquad
P^+=(I-KH)P^-(I-KH)^T+KRK^T.$$

A multiplicative SO(3) correction updates rotation. Observations use paired
capture-time hand poses. Camera quality changes the measurement covariance;
isolated large innovations are gated. Prediction timestamps never masquerade
as fresh camera observations. Symmetry is handled in residuals; cylinder axial
spin is explicitly excluded from observable rotation.

A fixed attachment anchor is established after startup. Both filter and anchor
innovation scores are logged:

$$\operatorname{NIS}=\nu^TS^{-1}\nu.$$

A suspected-slip alert requires a score above its reference chi-square threshold,
a meaningful physical displacement, and two consistent observations. The fixed
anchor helps detect slow drift that an adapting filter could absorb. Contact
forces and jaw changes provide supporting evidence. Thresholds and noise floors
are heuristic, so this statistic is not a calibrated probability of slip.

Default response is diagnostic logging; updated attachment estimates feed
additional Bi-RRT endpoint corrections before placement. `--stop-on-slip`
selects a stricter stop policy. An innovation alert alone does not increase force.

## 5. Task executive

```text
sample object and target; initialize dynamics
start asynchronous RGB-D worker
observe cloud; estimate surfaces, normals and pose
rank finite contact pairs with friction-cone load-support LPs
select a grasp with feasible endpoint IK and collision checks

for stage in [pregrasp, grasp, lift, upright_preplace, place, retreat]:
    if stage == grasp: pause at pregrasp
    refresh the observed attachment if holding an object
    solve endpoint IK
    plan current_q → goal_q with Bi-RRT
    smooth, time-scale and collision-check the joint trajectory
    while following trajectory:
        solve preview MPC at 100 Hz; apply inverse-dynamics torques at 1 kHz
        update gripper force control and safety guards
        consume camera measurements and hand-relative Kalman estimates
        log persistent suspected-slip events
    if stage == grasp: close jaws; verify bilateral force
    if stage == upright_preplace:
        observe orientation; use extra IK + Bi-RRT corrections if needed
    if stage == place: open jaws; switch estimator out of held mode

settle physically; measure target error and residual speed
report success only if all physical acceptance thresholds pass
```

The executable also guards stale observations, tracking error, unstable dynamics
and robot/table penetration. Ground-truth object poses are used for final
acceptance and validation, not for the online visual grasp planner.

## References

- [EECS 465 / ROB 422, Fall 2025](https://berenson.robotics.umich.edu/courses/fall2025iar/index.html): educational motivation and topic integration.
- [LaValle, Planning Algorithms](https://lavalle.pl/planning/): sampling-based motion planning.
- [Boyd and Vandenberghe, Convex Optimization](https://web.stanford.edu/~boyd/cvxbook/): optimization foundations.
- [OSQP MPC example](https://osqp.org/docs/examples/mpc.html): constrained QP-based predictive control.
- [Solà, Quaternion kinematics for the error-state Kalman filter](https://arxiv.org/abs/1711.02508): error-state rotation estimation.
