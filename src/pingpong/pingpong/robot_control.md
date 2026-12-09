# Robot trajectory

This file provides a derivation for the ping pong shot trajectory

## Choosing impact and return times

### Ball logistics

Vectors are expressed in `panda_link0` unless paddle coordinates are indicated. At each candidate impact time $t_h$, the kinematic equations give the ball's center $\mathbf p_h$ and incoming velocity $\mathbf v^-$.

$$ 
\mathbf p_h = \mathbf p_0 + \mathbf v_0 t_h + \frac{1}{2} \mathbf g t_h^2, \qquad \boxed{\mathbf v^- = \mathbf v_0 + \mathbf g t_h}.
$$

When the ball lands on the target, its center should be at $\mathbf p_L = (x_{target}, y_{target}, z_{target} + r)$, where $r$ is the ball radius. For a chosen duration $T > 0$ from impact to landing, we can solve for the outgoing velocity $\mathbf v^+$.

$$
\begin{aligned}
\mathbf p_L &= \mathbf p_h + \mathbf v^+ T + \frac{1}{2} \mathbf g T^2 \\
\implies \mathbf v^+ &= \frac{\mathbf p_L - \mathbf p_h}{T} - \frac{1}{2} \mathbf g T.
\end{aligned}
$$

### Paddle velocity at impact

For an approaching ball, a frictionless collision changes the ball's velocity along the paddle's outward normal, $\mathbf n_d$. The incoming and desired outgoing velocities therefore give

$$
\Delta \mathbf v = \mathbf v^+ - \mathbf v^-, \qquad \boxed{\mathbf n_d = \frac{\Delta \mathbf v}{\Vert\Delta \mathbf v\Vert}.}
$$

At offset $\rho$ from the face center, the contact velocity is $\mathbf v_\text{contact} = \mathbf v_\text{paddle} + \omega \times \rho$, where $\mathbf v_\text{paddle}$ is the face-center velocity and $\omega$ is the angular velocity. From collision physics (see `physics.py:_check_paddle_collision`) we can derive the required normal speed for paddle restitution coefficient $e$:

$$
\begin{aligned}
\Delta \mathbf v &= -(1 + e)\left[(\mathbf v^- - \mathbf v_\text{contact})^T \mathbf n_d\right]\mathbf n_d \\
\mathbf n_d^T\Delta \mathbf v &= -(1 + e)(\mathbf v^- - \mathbf v_\text{contact})^T \mathbf n_d \\
-\frac{\mathbf n_d^T\Delta \mathbf v}{1 + e} &= (\mathbf v^-)^T \mathbf n_d - \mathbf v_\text{contact}^T \mathbf n_d \\
\mathbf v_\text{contact}^T \mathbf n_d &= (\mathbf v^-)^T \mathbf n_d + \frac{\Vert\Delta \mathbf v\Vert}{1 + e} \\
\implies (\mathbf v_\text{paddle} + \omega \times \rho)^T \mathbf n_d &= (\mathbf v^-)^T \mathbf n_d + \frac{\Vert\Delta \mathbf v\Vert}{1 + e}.
\end{aligned}
$$

For simplicity, we'll hit the ball at the face center ($\rho = 0$) so $\mathbf v_\text{contact}= \mathbf v_\text{paddle}$. We choose zero tangential face-center velocity at impact.

$$
\begin{aligned}
 &\boxed{\mathbf p_\text{paddle} = \mathbf p_h - r \mathbf n_d} \\
\mathbf v_\text{paddle}^T \mathbf n_d &= (\mathbf v^-)^T \mathbf n_d + \frac{\Vert\Delta \mathbf v\Vert}{1 + e} \\
\implies &\boxed{\mathbf v_\text{paddle} = \left((\mathbf v^-)^T \mathbf n_d + \frac{\Vert\Delta \mathbf v\Vert}{1 + e}\right)\mathbf n_d.}
\end{aligned}
$$

>Note that frictionless collisions give $\mathbf v_\perp^T \mathbf n_d = 0 \implies(\mathbf v_\text{contact} + v_\perp)^T \mathbf n_d = \mathbf v_\text{contact}^T \mathbf n_d$.


### Position and velocity tasks

We want to find the joint position $\mathbf q_h$ and velocity $\dot{\mathbf q}_h$ at impact. The three DOF for the face center and two for the direction of its unit normal give a five-DOF task. Both targets are given in world coordinates. In order to enable off center hits, we additionally add two virtual prismatic joints that can slide along the paddle, so $\mathbf{q}_h \in \mathbb{R}^9$

At $t_h$, the configuration $\mathbf q_h$ must reach the desired face center and pointing direction,

$$
\underbrace{\begin{bmatrix}
\mathbf p(\mathbf q_h) \\ \mathbf n(\mathbf q_h)
\end{bmatrix}}_{x(\mathbf q_h)}
= \underbrace{\begin{bmatrix}
\mathbf p_\text{paddle} \\ \mathbf n_d
\end{bmatrix}}_{x_d(t_h)},
\qquad \mathbf n(\mathbf q) = {}^0|R_p(\mathbf q)\hat z
$$

where $^0|R_p$ expresses the paddle face orientation in world coordinates. At $\mathbf q_0$, we compute both faces' outward normals in world coordinates and simply choose the face with the larger dot product with $\mathbf n_d$. For a horizontal paddle, the upward-facing side is chosen when $n_{d,z}>0$ and the downward-facing side is chosen when $n_{d,z}<0$. We use the chosen face's kinematic chain throughout the stroke solve.

Since our orientation task is only 2 DOF, $J(\mathbf q)\in\mathbb R^{5\times9}$. Let $R_i={}^0|R_p(\mathbf q^{(i)})$. This can be shown concretely:

$$
\begin{aligned}
\mathbf x_{\mathrm{orient}}(\mathbf q) &= \mathbf n(\mathbf q)\\
\implies \dot{\mathbf x}_{\mathrm{orient}} &= \dot{\mathbf n}= \boldsymbol\omega\times\mathbf n. \\
R^T\dot{\mathbf n}
&= R^T(\boldsymbol\omega\times\mathbf n)\\
&= (R^T\boldsymbol\omega)\times(R^T\mathbf n)\\
&= (\omega_x^p,\omega_y^p,\omega_z^p)^T\times(0,0,1)^T\\
&= (\omega_y^p,-\omega_x^p,0)^T.
\end{aligned}
$$

Thus, spin about the z-axis can be left free. Using the selection matrix $A=\begin{bmatrix}1&0&0\\0&1&0\end{bmatrix}$, the angular Jacobian is hence

$$
\begin{aligned}
\boldsymbol\omega &= J_\omega\dot{\mathbf q},\\
\begin{bmatrix}\omega_x^p\\\omega_y^p\end{bmatrix}
&= A R^T\boldsymbol\omega = A R^T J_\omega\dot{\mathbf q}.
\end{aligned}
$$

### Null task
We want our arm to avoid singular positions so that we can plan an efficient and natural stroke. Consider the following cost functions:

$$
\begin{align}
C(q) &= \sigma_{min}(J(q)) \\
C(q) &= \kappa(J) = \frac{\sigma_{max}(J(q))}{\sigma_{min}(J(q))}
\end{align}
$$
It seems that we can achieve this goal by either maximizing (1), or minimizing (2)--this is not the case. Consider two strokes with $\kappa_1 = 10 / 1$ and $\kappa_2 = 1 / .1$ respectively. Using (2), both strokes are the same. But if we want a more efficient stroke, we'd likely prefer stroke 1, as we can command more velocity in the weakest direction and hence have the ability to satisfy our primary task using lesser joint speeds. This directly motivates the usage of (1). 

Taking this one step further, lets ask the question: can maximizing $\sigma_{min}$ irrespective of its initial value give us a less "optimal" stroke? Intuitively, increasing $\sigma_{min}$ doesnt necessarily guarantee that all other singular directions stay the same or grow larger. Though determining an "optimal" stroke here becomes subjective--a stroke with, say, with $\sigma_1 = 10, \sigma_2 = 1$ may actually be more optimal than $\sigma_1 = 3, \sigma_2 = 2$ despite having a lesser $\sigma_{min}$. Its "optimality" depends on the commanded task velocities, which are dependent upon the incoming shot. This motivates the following cost function 

$$
C(q) = \frac{1}{5} \sum_{i=1}^5 \frac{1}{\sigma_i(J(q))^2}
$$

Now as $\sigma_i \rightarrow 0$, $C(q) \rightarrow \infty$ so large singular values cannot compensate for small singular values. This rewards capability in every direction, and gives an even greater reward for improving a weak direction. Writing the secondary task, we have
$$
\begin{align*}
\dot{q_s} &= -\lambda \, \nabla C(q) \\
&= \frac{2 \lambda}{5} \sum_{i=1}^5 \sigma_i^{-3} \nabla \sigma_i \\
\end{align*}
$$
Where $\nabla \sigma_i$ can be derived as follows:
$$
\begin{align*}
J v_i &= \sigma_i u_i \\
\implies (J v_i)' &= (\sigma_i u_i)' \\
J' v_i + J v_i' &= \sigma_i' u_i + \sigma_i u_i' \\
\implies u_i^T J' v_i + (u^T J) v_i' &= 1 \sigma_i' + \sigma_i u_i^T u_i' \\
u_i^T J' v_i + (\sigma_i v_i^T) v_i' &= \sigma_i' + (0) \\
u_i^T J' v_i &= \sigma_i' 
\end{align*}
$$
*this derivation follows from MIT's course, [Matrix Methods in Data Analysis, Signal Processing, And Machine Learning](https://ocw.mit.edu/courses/18-065-matrix-methods-in-data-analysis-signal-processing-and-machine-learning-spring-2018/resources/lecture-16-derivatives-of-inverse-and-singular-values/)*

The above methods clearly avoid singular positions, but they are computationally expensive and potentially difficult to optimize. To remedy this, consider the following cost function (courtesy of Prof Gunter):
$$
C(q) = \frac{1}{2} ||q - q_{\mathrm mid}||^2.
$$

For the Panda robot utilized here, singularities are largely located at the extents of the workspace (or also very close to the center) where joints must be fully extended or folded back on themselves. Intuitively, this cost function can achieve nearly the same results as the above functions by preferring to not fully extend the joints in either direction.


### Weighted Jacobian

We normalize each joint velocity by " $\dot q_{i,\max}$". With $W=\operatorname{diag}(\dot q_{1,\max},\ldots,\dot q_{9,\max})$, this gives

$$
\dot{\bar q}_i = \frac{\dot q_i}{\dot q_{i,\max}},
\qquad \dot{\bar q}=W^{-1}\dot q,
\qquad \dot q=W\dot{\bar q}.
$$

Substituting for $\dot q$ in the primary task shows why $W$ scales the columns of $J_p$.

$$
\dot x_p=J_p\dot q=\underbrace{J_pW}_{\bar J_p}\dot{\bar q},
\qquad \dot{\bar q}_p=\bar J_p^+\dot x_p,
\qquad \dot q_p=W\bar J_p^+\dot x_p.
$$

We use the Panda URDF's velocity limits for the arm weights and choose a reference speed of $0.1\,\mathrm{m/s}$ for the two virtual paddle sliders to make moving the contact point more expensive. Starting at the paddle center, this favors using the arm when either motion can reach the ball.

To minimize the cost function in weighted coordinates, we need its gradient in the weighted coordinates. The primary task however is expressed in unnormalized coordinates so we'll want to use $N = I-J_p^+J_p$ project to onto its null space. Let $P = I-\bar J_p^+\bar J_p$ be the null operator for $\bar J_p$. Using $J_p=\bar J_p W^{-1}$ and the column gradient $g_q=\nabla_q C$,

$$
\begin{align*}
N &= I-J_p^\# J_p\\
  &= WW^{-1}-W\bar J_p^+\bar J_p W^{-1}\\
  &= W(I-\bar J_p^+\bar J_p)W^{-1}=WPW^{-1},\\
\end{align*}
$$
We can now express $P$ in terms of $N$.  As $$g_{\bar q} = Wg_q$$,
$$
\begin{align*}
\Delta\bar q_s
  &= -\lambda P(Wg_q)\\
  &= -\lambda (W^{-1}NW)(Wg_q)\\
  &= -\lambda W^{-1}NW^2g_q.\\[4pt]
\Delta q_s
  &= W\Delta\bar q_s\\
  &= -\lambda NW^2g_q.
\end{align*}
$$


The Newton solver uses the same scaling for increments, $\Delta q=W\Delta\bar q$. Writing $J_p^\#=W(J_pW)^+$ for the undamped weighted inverse, the primary and secondary tasks are
$$
\begin{align*}
\dot{q_p} &= J_p^\# \dot{x_p} \\
\dot{q_s} &= - \lambda W^2 \nabla C(q) \\
\dot{q} &= \dot{q_p} + (I - J_p^\# J_p)\dot{q_s}
\end{align*}
$$


### Newton Raphson
 
At iteration $i$, let $J_{p,i}=J_p(\mathbf q^{(i)})$ be the primary task jacobian. For step size $c$ and the null task the Newton-Raphson joint update is therefore

$$
\begin{align*}
\mathbf q^{(i+1)}
&= \mathbf q^{(i)} + \Delta\mathbf q_i \\
&= \mathbf q^{(i)} + c\left(
J_{p,i}^{\#}
\begin{bmatrix}
\mathbf p_{\text{paddle}}-\mathbf p(\mathbf q^{(i)}) \\
A R_i^T(\mathbf n_i \times \mathbf n_d)
\end{bmatrix}
- \lambda\bigl(I-J_{p,i}^{\#}J_{p,i}\bigr)W^2\nabla C(\mathbf q^{(i)})
\right).
\end{align*}
$$

Once the face center and normal match their targets within tolerance, take $\mathbf q_h$ as the solution. At impact we command the face-center velocity $\mathbf v_\text{paddle}$ and let tilt rates follow from the minimum norm solution provided by the inverse

$$
\boxed{\dot{\mathbf q}_h = J(\mathbf q_h)^\dagger
\mathbf v_\text{paddle}.}
$$

### Joint trajectory
We can finally define the joint trajectory via a quintic function with the following endpoint conditions.

$$
\begin{aligned}
\mathbf q_c(0) &= \mathbf q_0, & \dot{\mathbf q}_c(0) &= 0, \\
\mathbf q_c(t_h) &= \mathbf q_h, & \dot{\mathbf q}_c(t_h) &= \dot{\mathbf q}_h.
\end{aligned}
$$

We set $\ddot{\mathbf q}_c(0) = \ddot{\mathbf q}_c(t_h) = 0$. The recovery uses
another quintic from the impact state to rest at home, with zero acceleration at
both ends. Position, velocity, and acceleration then match at each segment boundary.

