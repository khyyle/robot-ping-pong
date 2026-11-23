# Robot trajectory

This file provides a derivation for the ping pong shot trajectory

## Fixed hitting plane

### Ball logistics
Let $x = x_h$ be the fixed plane in `panda_link0` where we want the ball's center to be at impact. All vectors below are expressed in this frame. Given a ball release $(\mathbf p_0, \mathbf v_0)$ we can solve for the time the ball reaches the plane:

$$
\begin{aligned}
x_h &= p_{0,x} + v_{0,x} t_h \\
\implies &\boxed{t_h = \frac{x_h - p_{0,x}}{v_{0,x}}.}
\end{aligned}
$$

At this instant, the kinematic equations give the ball's center $\mathbf p_h$ and incoming velocity $\mathbf v^-$.

$$ 
\mathbf p_h = \mathbf p_0 + \mathbf v_0 t_h + \frac{1}{2} g t_h^2, \qquad \boxed{\mathbf v^- = \mathbf v_0 + \mathbf g t_h}.
$$

When the ball lands on the target, its center should be at $\mathbf p_L = (x_{target}, y_{target}, z_{target} + r)$, where $r$ is the ball radius. For a chosen duration $T > 0$ from impact to landing, we can solve for the outgoing velocity $\mathbf v^+$.

$$
\begin{aligned}
\mathbf p_L &= \mathbf p_h + \mathbf v^+ T + \frac{1}{2} \mathbf g T^2 \\
\implies \mathbf v^+ &= \frac{\mathbf p_L - \mathbf p_h}{T} - \frac{1}{2} \mathbf g T.
\end{aligned}
$$
For now, assume $T$ gives a shot that properly clears the table net and reaches the target on the way down.

### Paddle velocity at impact

For an approaching ball, a frictionless collision changes the ball's velocity along the paddle's outward normal, $\mathbf n_p$. The incoming and desired outgoing velocities therefore give

$$
\Delta \mathbf v = \mathbf v^+ - \mathbf v^-, \qquad \boxed{\mathbf n_p = \frac{\Delta \mathbf v}{\Vert\Delta \mathbf v\Vert}.}
$$

At offset $\rho$ from the face center, the contact velocity is $\mathbf v_\text{contact} = \mathbf v_\text{paddle} + \omega \times \rho$, where $\mathbf v_\text{paddle}$ is the face-center velocity and $\omega$ is the angular velocity. From collision physics (see `physics.py:_check_paddle_collision`) we can derive the required normal speed for paddle restitution coefficient $e$:

$$
\begin{aligned}
\Delta \mathbf v &= -(1 + e)\left[(\mathbf v^- - \mathbf v_\text{contact})^T \mathbf n_p\right]\mathbf n_p \\
\mathbf n_p^T\Delta \mathbf v &= -(1 + e)(\mathbf v^- - \mathbf v_\text{contact})^T \mathbf n_p \\
-\frac{\mathbf n_p^T\Delta \mathbf v}{1 + e} &= (\mathbf v^-)^T \mathbf n_p - \mathbf v_\text{contact}^T \mathbf n_p \\
\mathbf v_\text{contact}^T \mathbf n_p &= (\mathbf v^-)^T \mathbf n_p + \frac{\Vert\Delta \mathbf v\Vert}{1 + e} \\
\implies (\mathbf v_\text{paddle} + \omega \times \rho)^T \mathbf n_p &= (\mathbf v^-)^T \mathbf n_p + \frac{\Vert\Delta \mathbf v\Vert}{1 + e}.
\end{aligned}
$$

For simplicity, we'll hit the ball at the face center ($\rho = 0$) so $\mathbf v_\text{contact}= \mathbf v_\text{paddle}$. We choose zero tangential face-center velocity at impact.

$$
\begin{aligned}
 &\boxed{\mathbf p_\text{paddle} = \mathbf p_h - r \mathbf n_p} \\
\mathbf v_\text{paddle}^T \mathbf n_p &= (\mathbf v^-)^T \mathbf n_p + \frac{\Vert\Delta \mathbf v\Vert}{1 + e} \\
\implies &\boxed{\mathbf v_\text{paddle} = \left((\mathbf v^-)^T \mathbf n_p + \frac{\Vert\Delta \mathbf v\Vert}{1 + e}\right)\mathbf n_p.}
\end{aligned}
$$

>Note that frictionless collisions give $\mathbf v_\perp \mathbf n_p = 0 \implies(\mathbf v_\text{contact} + v_\perp)^T \mathbf n_p = \mathbf v_\text{contact}^T \mathbf n_p$. 


### Joint Trajectory

We want to find the joint position $\mathbf q_h$ and velocity $\dot{\mathbf q}_h$ at impact. For any joint configuration $\mathbf q$, $x(\mathbf q)$ gives the paddle face's center and outward normal. Our task is 5 DOF: 3 for the face center, and 2 for the paddle normal. Let $\theta_1,\theta_2$ be the tilt and pan of the normal vector in the world frame.

At $t_h$, the configuration $\mathbf q_h$ must reach the desired face center and pointing direction,

$$
\underbrace{\begin{bmatrix}
p_x(\mathbf q_h) \\ p_y(\mathbf q_h) \\ p_z(\mathbf q_h) \\
\theta_1(\mathbf q_h) \\ \theta_2(\mathbf q_h)
\end{bmatrix}}_{x(\mathbf q_h)}
= \underbrace{\begin{bmatrix}
p_{\text{paddle},x} \\ p_{\text{paddle},y} \\ p_{\text{paddle},z} \\
\theta_{1,d} \\ \theta_{2,d}
\end{bmatrix}}_{x_d(t_h)},
\qquad \mathbf n(\mathbf q) = {}^0|R_p(\mathbf q)\hat z
$$

where $^0|R_p$ expresses the paddle face orientation in world coordinates. We use the full normals to compute the tilt. Let $R_0 = {}^0|R_p(\mathbf q_0)$ be its ready orientation and $\mathbf n_0 = R_0\hat z$ its ready normal. The angle $\theta$ measures the tilt needed to align $\mathbf n_0$ with $\mathbf n_p$.

$$
\begin{aligned}
\Vert \mathbf n_0 \times \mathbf n_p \Vert &= \Vert\mathbf n_0\Vert \,\Vert\mathbf n_p\Vert \sin\theta = \sin\theta \\
\mathbf n_0^T\mathbf n_p &= \Vert\mathbf n_0\Vert \,\Vert\mathbf n_p\Vert \cos\theta = \cos\theta \\

\end{aligned}
$$

Since on the unit circle $(x,y) = (\cos\theta, \sin\theta)$, 

$$
\begin{aligned}
\implies \theta &= \operatorname{atan2}(y,x) \\
&= \operatorname{atan2}(\Vert\mathbf n_0 \times \mathbf n_p \Vert,\mathbf n_0^T\mathbf n_p).
\end{aligned}
$$

The cross product $\mathbf n_0 \times \mathbf n_p$ is perpendicular to both normals so rotating about it by $\theta$ goes from $\mathbf n_0$ to $\mathbf n_p$:

$$
\mathbf n_p = \operatorname{Rot}\left(\frac{\mathbf n_0 \times \mathbf n_p}{\Vert \mathbf n_0 \times \mathbf n_p \Vert},\theta\right) \mathbf n_0.
$$

If the normal vectors are equal, no rotation is needed. If they are directly opposite, we can use the other face and its kinematic chain instead.

For our task, $J(\mathbf q)\in\mathbb R^{5\times7}$. The choice of zero angular velocity at impact requires $\omega_x = \omega_y = 0$, while $\omega_z$ is free since it leaves the normal vector unchanged.

$$
\underbrace{\begin{bmatrix}
\dot p_x \\ \dot p_y \\ \dot p_z \\ \omega_x \\ \omega_y
\end{bmatrix}}_{\dot{\mathbf x}}
= J(\mathbf q)\dot{\mathbf q},
\qquad \dot{\mathbf x}_d(t_h) = \begin{bmatrix} \mathbf v_\text{paddle} \\ 0 \\ 0 \end{bmatrix}.
$$

We can use Newton-Raphson to find $\mathbf q_h$ starting at $\mathbf q^{(0)} = \mathbf q_0$. At iteration $i$, use the current normal $\mathbf n_i = R_i\hat z$ in place of $\mathbf n_0$ in the axis-angle formula above. If $Q_i$ is that tilt rotation, the desired face orientation is $R_d = Q_i R_i$. Its Z axis is $R_d\hat z = Q_i\mathbf n_i = \mathbf n_p$. The desired normal $\mathbf n_p$ stays fixed throughout the solve.

Stack the face-center position error and the two in-plane components of the rotation matrix error $e_R(R_d, R_i)$ to get $e_i$.

$$
\mathbf q^{(i+1)} = \mathbf q^{(i)} + c J(\mathbf q^{(i)})^\dagger e_i, \qquad 0 < c \leq 1.
$$

Once the face center and normal match their targets within tolerance, take $\mathbf q_h$ as the solution.

$$
J(\mathbf q_h)\dot{\mathbf q}_h = \dot{\mathbf x}_d(t_h)
\qquad \implies \qquad
\boxed{\dot{\mathbf q}_h = J(\mathbf q_h)^\dagger \dot{\mathbf x}_d(t_h).}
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

