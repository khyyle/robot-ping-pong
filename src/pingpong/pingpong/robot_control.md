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


### Joint Trajectory

We want to find the joint position $\mathbf q_h$ and velocity $\dot{\mathbf q}_h$ at impact. The three DOF for the face center and two for the direction of its unit normal give a five-DOF task. Both targets are given in world coordinates.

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

Since our orientation task is only 2 DOF, $J(\mathbf q)\in\mathbb R^{5\times7}$. Let $R_i={}^0|R_p(\mathbf q^{(i)})$. This can be shown concretely:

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

Assembling the orientation task with the position task we have

$$
\underbrace{\begin{bmatrix}
J_v \\
A R_i^T J_\omega
\end{bmatrix}}_{J(\mathbf q^{(i)})}
\,\Delta\mathbf q
\approx
\underbrace{\begin{bmatrix}
\mathbf p_\text{paddle} - \mathbf p(\mathbf q^{(i)}) \\
A R_i^T(\mathbf n_i \times \mathbf n_d)
\end{bmatrix}}_{e_i}.
$$

This gives the newton raphson joint update:

$$
 \Delta\mathbf q = J(\mathbf q^{(i)})^\dagger e_i,
\qquad \mathbf q^{(i+1)} = \mathbf q^{(i)} + c\,\Delta\mathbf q, \qquad 0 < c \leq 1.
$$

Once the face center and normal match their targets within tolerance, take $\mathbf q_h$ as the solution. At impact we command the face-center velocity $\mathbf v_\text{paddle}$ and zero tilt rates about paddle $x$ and $y$.

$$
\boxed{\dot{\mathbf q}_h = J(\mathbf q_h)^\dagger
\begin{bmatrix}\mathbf v_\text{paddle}\\0\\0\end{bmatrix}.}
$$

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

