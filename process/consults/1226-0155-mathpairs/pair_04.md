# Problem
user
In coordinate space, $A = (1,2,3),$ $B = (5,3,1),$ and $C = (3,4,5).$  Find the orthocenter of triangle $ABC.$
Please reason step by step, and put your final answer within \boxed{}.
assistant
<think>


# Right answer
\left( \frac{5}{2}, 3, \frac{7}{2} \right)

# TEXT A
Here's a thinking process to find the orthocenter of triangle $ABC$:

1.  **Understand the Goal:** The objective is to find the orthocenter of the triangle formed by three given points in 3D space: $A(1,2,3)$, $B(5,3,1)$, and $C(3,4,5)$.

2.  **Definitions:**
    *   The orthocenter of a triangle is the intersection point of the three altitudes of the triangle.
    *   An altitude is a line segment passing through a vertex of the triangle and perpendicular to the opposite side.

3.  **Strategy:**
    *   Find the equation of the line passing through $A$ and $B$ (side $c$).
    *   Find the equation of the line passing through $B$ and $C$ (side $a$).
    *   Find the equation of the line passing through $C$ and $A$ (side $b$).
    *   Find the altitude from $C$ to side $AB$. (Perpendicular to line $AB$ through $C$).
    *   Find the altitude from $A$ to side $BC$. (Perpendicular to line $BC$ through $A$).
    *   Find the intersection of the altitude from $C$ and the altitude from $A$. This intersection is the orthocenter.
    *   *Check*: Do the altitudes lie in the plane of the triangle? Yes, the problem is in "coordinate space" (3D), but the points define a triangle, which is a 2D object. However, the problem doesn't specify the plane equation, so we assume the triangle is in a specific plane in 3D space. The altitudes must lie within that plane. The intersection is found where two lines in the plane intersect.

    *Wait, a potential pitfall*: The problem says "In coordinate space". Does this imply the triangle is in 3D space, and we are looking for the 3D coordinates of the orthocenter? Or does it imply 2D coordinate space with $(x,y,z)$ being a typo and it meant $(x,y)$?
    Given the points are 3D points, the triangle is a 2D object embedded in 3D space. The "orthocenter" is a specific point in that plane. Since the points are given in 3D, the resulting coordinates should be (x,y,z). So, yes, it is a 3D problem.

    Let's proceed by finding the equations of the altitudes.

4.  **Step 1: Calculate vectors and dot products to check the type of triangle (optional but good for verification).**
    *   $\vec{AB} = B - A = (5-1, 3-2, 1-3) = (4, 1, -2)$.
    *   $\vec{BC} = C - B = (3-5, 4-3, 5-1) = (-2, 1, 4)$.
    *   $\vec{CA} = A - C = (1-3, 2-4, 3-5) = (-2, -2, -2)$.
    *   Check dot products:
        *   $\vec{AB} \cdot \vec{BC} = 4(-2) + 1(1) + (-2)(4) = -8 + 1 - 8 = -15$. (Not 90 degrees at B).
        *   $\vec{BC} \cdot \vec{CA} = (-2)(-2) + 1(-2) + 4(-2) = 4 - 2 - 8 = -6$.
        *   $\vec{CA} \cdot \vec{AB} = (-2)(4) + (-2)(1) + (-2)(-2) = -8 - 2 + 4 = -6$.
    *   Since none are 0, it's an acute or obtuse triangle.

5.  **Step 2: Find equation of altitude from A to BC (let's call it $h_A$).**
    *   This line passes through $A(1,2,3)$.
    *   It is perpendicular to the vector $\vec{BC}$ or line $BC$.
    *   Direction vector of line $BC$ is $\vec{v}_{BC} = (-2, 1, 4)$.
    *   The line $h_A$ passes through $A(1,2,3)$ and is perpendicular to the vector $\vec{BC}$.
    *   Wait, an altitude is perpendicular to the *line containing the opposite side*.
    *   Equation of line $h_A$: Point $P_0 = A(1,2,3)$, direction vector $\vec{d}_{h_A}$ is perpendicular to $\vec{BC}$. But what defines $\vec{d}_{h_A}$ fully? It must be in the plane $ABC$.
    *   *Correction/Refinement*: In 3D space, the orthocenter lies in the plane of the triangle. However, if we are just asked for the orthocenter, we don't necessarily need to parametrize the 3D line of the altitude if we know the orthocenter is the unique intersection of altitudes *in the plane of the triangle*. But how do we find it?

    *   **Alternative Approach (Plane Intersection):**
        The orthocenter is the intersection of any two altitudes.
        However, we need to be careful: The "altitude" from $A$ is the line through $A$ perpendicular to $BC$ **and lying in the plane of the triangle**.
        If we just take a line through $A$ perpendicular to vector $\vec{BC}$ in 3D, that line is actually a line of infinite length perpendicular to the *plane* of $BC$? No, that's not right. The line perpendicular to a vector in 3D space is a plane (all points $x$ such that $(x-A)\cdot\vec{v}=0$).
        
        Let's clarify.
        In 2D geometry, the altitude is a line perpendicular to the base.
        In 3D space, the triangle lies in a plane $\Pi$. The altitude from $A$ is a line segment in $\Pi$ that passes through $A$ and is perpendicular to $BC$.
        However, the condition "perpendicular to $BC$" only constrains the direction to be orthogonal to $\vec{BC}$. It does not constrain it to be in the plane $\Pi$.
        But the altitude must lie *in the plane $\Pi$*.
        So, the direction of the altitude from $A$, let's call it $\vec{d}_1$, must satisfy:
        1. $\vec{d}_1 \cdot \vec{BC} = 0$ (Perpendicular to $BC$).
        2. $\vec{d}_1 \cdot \vec{AB} = 0$ (Perpendicular to the normal of the plane? No, this is to ensure it lies *in* the plane).
        
        Actually, finding the normal vector to the plane $ABC$ is a standard first step. Let $\vec{n}$ be the normal vector to the plane $ABC$.
        $\vec{n} = \vec{AB} \times \vec{AC}$ (or similar).
        
        Once we have $\vec{n}$, we know that any line lying in the plane $ABC$ has a direction vector that is orthogonal to $\vec{n}$.
        
        So, let's calculate $\vec{n}$.

6.  **Step 3: Calculate the normal vector to the plane $ABC$.**
    *   $\vec{AB} = (4, 1, -2)$
    *   $\vec{AC} = C - A = (3-1, 4-2, 5-3) = (2, 2, 2)$.
    *   $\vec{n} = \vec{AB} \times \vec{AC} = \begin{vmatrix} \mathbf{i} & \mathbf{j} & \mathbf{k} \\ 4 & 1 & -2 \\ 2 & 2 & 2 \end{vmatrix}$.
    *   $\vec{n} = \mathbf{i}(2 - (-4)) - \mathbf{j}(8 - (-4)) + \mathbf{k}(8 - 2)$
    *   $\vec{n} = \mathbf{i}(2+4) - \mathbf{j}(8+4) + \mathbf{k}(6)$
    *   $\vec{n} = (6, -12, 6)$.
    *   Simplify by dividing by 6: $\vec{n} = (1, -2, 1)$.

    Let's verify the plane equation:
    $1(x - 1) - 2(y - 2) + 1(z - 3) = 0$
    $x - 1 - 2y + 4 + z - 3 = 0$
    $x - 2y + z = 0$.
    Check points:
    $A(1,2,3): 1 - 4 + 3 = 0$. (OK)
    $B(5,3,1): 5 - 6 + 1 = 0$. (OK)
    $C(3,4,5): 3 - 8 + 5 = 0$. (OK)
    Plane equation: $x - 2y + z = 0$.

7.  **Step 4: Define the altitude from $A$ to line $BC$.**
    *   The altitude must pass through $A(1,2,3)$.
    *   It must be perpendicular to the vector $\vec{BC} = (-2, 1, 4)$.
    *   It must lie in the plane $x - 2y + z = 0$.
    *   So the direction vector $\vec{d}_1$ of the altitude must satisfy:
        1. $\vec{d}_1 \cdot \vec{BC} = 0$
        2. $\vec{d}_1 \cdot \vec{n} = 0$ (since it lies in the plane).
    *   We have $\vec{BC} = (-2, 1, 4)$ and $\vec{n} = (1, -2, 1)$.
    *   We need $\vec{d}_1 = u \vec{BC} + v \vec{n}$? No, $\vec{d}_1$ is orthogonal to $\vec{n}$ and $\vec{BC}$.
    *   Wait, $\vec{d}_1$ is perpendicular to $\vec{BC}$ and $\vec{d}_1$ is in the plane.
    *   Actually, $\vec{d}_1$ must be orthogonal to $\vec{BC}$ and also orthogonal to $\vec{n}$ (to be in the plane).
    *   So $\vec{d}_1$ is parallel to the cross product $\vec{BC} \times \vec{n}$.
    *   Let's calculate $\vec{d}_1 = \vec{BC} \times \vec{n}$.
        $\vec{BC} = (-2, 1, 4)$
        $\vec{n} = (1, -2, 1)$
        $\vec{d}_1 = \begin{vmatrix} \mathbf{i} & \mathbf{j} & \mathbf{k} \\ -2 & 1 & 4 \\ 1 & -2 & 1 \end{vmatrix}$
        $\vec{d}_1 = \mathbf{i}(1(1) - 4(-2)) - \mathbf{j}(-2(1) - 4(1)) + \mathbf{k}(-2(-2) - 1(1))$
        $= \mathbf{i}(1 + 8) - \mathbf{j}(-2 - 4) + \mathbf{k}(4 - 1)$
        $= \mathbf{i}(9) - \mathbf{j}(-6) + \mathbf{k}(3)$
        $= (9, 6, 3)$.
    *   This vector can be simplified by dividing by 3: $\vec{u} = (3, 2, 1)$.
    *   So the altitude line from $A$ passes through $A(1,2,3)$ and has direction $(3, 2, 1)$.
    *   Line 1: $\frac{x - 1}{3} = \frac{y - 2}{2} = \frac{z - 3}{1}$.
    *   Parametric: $x = 3t + 1, y = 2t + 2, z = t + 3$.

8.  **Step 5: Define the altitude from $B$ to line $AC$.**
    *   Passes through $B(5,3,1)$.
    *   Must be perpendicular to $\vec{AC} = (2, 2, 2)$.
    *   Must lie in the plane $x - 2y + z = 0$.
    *   Direction vector $\vec{d}_2$ must be orthogonal to $\vec{AC}$ and $\vec{n}$.
    *   Compute $\vec{d}_2 = \vec{AC} \times \vec{n}$.
        $\vec{AC} = (2, 2, 2)$
        $\vec{n} = (1, -2, 1)$
        $\vec{d}_2 = \begin{vmatrix} \mathbf{i} & \mathbf{j} & \mathbf{k} \\ 2 & 2 & 2 \\ 1 & -2 & 1 \end{vmatrix}$
        $= \mathbf{i}(2(1) - 2(-2)) - \mathbf{j}(2(1) - 2(2)) + \mathbf{k}(2(-2) - 2(1))$
        $= \mathbf{i}(2 + 4) - \mathbf{j}(2 - 4) + \mathbf{k}(-4 - 2)$
        $= 6\mathbf{i} - (-2)\mathbf{j} + (-6)\mathbf{k}$
        $= (6, 2, -6)$.
    *   Simplify by dividing by 2: $\vec{v} = (3, 1, -3)$.
    *   Line 2: Passes through $B(5,3,1)$ with direction $(3, 1, -3)$.
    *   Parametric: $x = 3s + 5, y = s + 3, z = -3s + 1$.

9.  **Step 6: Find intersection of Line 1 and Line 2.**
    *   We need to solve for parameters $t$ and $s$ such that the coordinates match.
    *   $3t + 1 = 3s + 5$  =>  $3t - 3s = 4$  => $t - s = 4/3$  (Eq 1)
    *   $2t + 2 = s + 3$  =>  $2t - s = 1$      (Eq 2)
    *   $t + 3 = -3s + 1$  =>  $t + 3s = -2$    (Eq 3)

    From Eq 2: $s = 2t - 1$.
    Substitute into Eq 3: $t + 3(2t - 1) = -2$
    $t + 6t - 3 = -2$
    $7t = 1$ => $t = 1/7$.
    Then $s = 2(1/7) - 1 = 2/7 - 7/7 = -5/7$.

    Check consistency with Eq 1: $t - s = 1/7 - (-5/7) = 6/7$.
    From Eq 1: $t - s = 4/3 \approx 1.33$.
    Wait, $6/7 \neq 4/3$.
    Calculation error somewhere. Let's recheck.

    Line 1 (Altitude from A):
    Passes through $A(1,2,3)$. Direction $\vec{u} = (3, 2, 1)$.
    $x = 1 + 3t$
    $y = 2 + 2t$
    $z = 3 + t$

    Line 2 (Altitude from B):
    Passes through $B(5,3,1)$. Direction $\vec{v} = (3, 1, -3)$.
    $x = 5 + 3s$
    $y = 3 + s$
    $z = 1 - 3s$

    Equations:
    1) $1 + 3t = 5 + 3s \Rightarrow 3t - 3s = 4 \Rightarrow t - s = 4/3$
    2) $2 + 2t = 3 + s \Rightarrow s = 2t - 1$
    3) $3 + t = 1 - 3s \Rightarrow t + 3s = -2$

    Substitute (2) into (1):
    $3t - 3(2t - 1) = 4$
    $3t - 6t + 3 = 4$
    $-3t = 1 \Rightarrow t = -1/3$.
    Substitute $t$ into (2): $s = 2(-1/3) - 1 = -2/3 - 3/3 = -5/3$.

    Check with (3): $t + 3s = -1/3 + 3(-5/3) = -1/3 - 5 = -16/3$.
    But equation (3) says $t + 3s = -2$.
    $-16/3 = -5.33$, which is not $-2$.

    Where: Did I compute the cross product $\vec{d}_2$ correctly? Or maybe the altitude is not simply defined by $\vec{v} = \vec{AC} \times \vec{n}$?
    Let's check the logic of finding the direction of the altitude.
    The altitude from $B$ must be perpendicular to $AC$. So $\vec{d}_2 \cdot \vec{AC} = 0$.
    Also, the altitude must lie in the plane $ABC$. So $\vec{d}_2 \cdot \vec{n} = 0$.
    Therefore, $\vec{d}_2$ must be parallel to $\vec{AC} \times \vec{n}$.
    My calculation:
    $\vec{AC} = (2, 2, 2)$.
    $\vec{n} = (1, -2, 1)$.
    $\vec{AC} \times \vec{n} = (2, 2, 2) \times (1, -2, 1)$.
    i(2*1 - 2*(-2)) - j(2*1 - 2*1) + k(2*(-2) - 2*1)
    i(2 + 4) - j(2 - 2) + k(-4 - 2)
    = (6, 0, -6).
    Wait, earlier I calculated:
    $\vec{AC} = (2,2,2)$. $\vec{n}=(1,-2,1)$.
    $i: 2*1 - 2*(-2) = 2 + 4 = 6$. Correct.
    $j: -(2*1 - 2*1) = -(2-2) = 0$.
    Wait, in my earlier calculation I wrote:
    $- \mathbf{j}(-2(1) - 4(1))$? No, that was the previous calculation.
    Let me re-calculate carefully.
    $\vec{AC} = (2,2,2)$
    $\vec{n} = (1,-2,1)
    Cross product:
    i component: $2 * 1 - 2 * (-2) = 2 + 4 = 6$.
    j component: -(2 * 1 - 2 * 1) = -(2 - 2) = 0.
    k component: $2 * (-2) - 2 * 1 = -4 - 2 = -6$.
    So vector is $(6, 0, -6)$.
    Simplify: $(1, 0, -1)$.
    Wait, in step 7 I calculated:
    $\vec{d}_2 = (6, 2, -6)$. That was wrong.
    Let's re-verify the previous calculation step:
    Earlier I wrote:
    $\vec{d}_2 = \begin{vmatrix} \mathbf{i} & \mathbf{j} & \mathbf{k} \\ 2 & 2 & 2 \\ 1 & -2 & 1 \end{vmatrix}$
    $= \mathbf{i}(2(1) - 2(-2)) - \mathbf{j}(2(1) - 2(1)) + \mathbf{k}(2(-2) - 2(1))$
    $= \mathbf{i}(2+4) - \mathbf{j}(2-2) + \mathbf{k}(-4-2)$
    $= 6\mathbf{i} - 0\mathbf{j} - 6\mathbf{k} = (6, 0, -6)$.
    So the direction is $(1, 0, -1)$ or $(-1, 0, 1)$.
    Wait, in step 7 I had $(6, 2, -6)$ earlier. Where did the 2 come from in the j-component?
    In step 7: "$- \mathbf{j}(2(1) - 2(2))$". Wait. The j-component is $-(2 \cdot 1 - 2 \cdot 1) = -(2 - 2) = 0$.
    Ah, I see. In step 7 I wrote: "$- \mathbf{j}(2(1) - 2(2))$". That's wrong. The determinant term for j is $2*1 - 2*1$.
    The matrix is:
    Row 1: 2 2 2
    Row 2: 1 -2 1
    So, for j: -(2*1 - 2*1) = 0.
    Okay, so the direction is $(6, 0, -6)$ or $(1, 0, -1)$.
    Wait, earlier I wrote: "$\vec{d}_2 = (6, 2, -6)$". That was a mistake in the thought process just now.
    Let's re-calculate the cross product for line 1 direction too.
    $\vec{AB} = (4,1,-2)$
    $\vec{AC} = (2,2,2)$
    $\vec{n} = \vec{AB} \times \vec{AC}$
    Wait, in Step 5 I calculated $\vec{n} = (6, -12, 6)$ which simplifies to $(1, -2, 1)$.
    Let's recheck $\vec{AB} \times \vec{AC}$ calculation.
    $\vec{AB} = (4,1,-2)$
    $\vec{AC} = (2,2,2)$
    $i: 1*2 - (-2)*2 = 2 + 4 = 6$
    $j: - (4*2 - (-2)*2) = - (8 + 4) = -12$
    $k: 4*2 - 1*2 = 8 - 2 = 6$
    So $\vec{n} = (6, -12, 6) = 6(1, -2, 1)$. Correct.

    Now, altitude direction from A to BC.
    $\vec{BC} = (-2, 1, 4)$.
    We need $\vec{d}_1$ such that $\vec{d}_1 \cdot \vec{BC} = 0$ and $\vec{d}_1 \cdot \vec{n} = 0$.
    So $\vec{d}_1 = \vec{BC} \times \vec{n}$.
    $\vec{BC} = (-2, 1, 4)$
    $\vec{n} = (1, -2, 1)$
    $\vec{BC} \times \vec{n} = \begin{vmatrix} i & j & k \\ -2 & 1& 4\\ 1& -2& 1 \end{vmatrix}$
    $i: 1(1) - 4(-2) = 1 + 8 = 9$
    $j: -(-2(1) - 4(1)) = -(-2 - 4) = 6$
    $k: -2(-2) - 1(1) = 4 - 1 = 3$
    So $(9, 6, 3)$ which is $3(3, 2, 1)$.
    So $\vec{d}_1 = (3, 2, 1)$. This matches my previous calculation.

    Now, altitude direction from B to AC.
    We need $\vec{d}_2$ such that $\vec{d}_2 \cdot \vec{AC} = 0$ and $\vec{d}_2 \cdot \vec{n} = 0$.
    So $\vec{d}_2 = \vec{AC} \times \vec{n}$.
    $\vec{AC} = (2, 2, 2)$
    $\vec{n} = (1, -2, 1)$
    $\vec{AC} \times \vec{n} = \begin{vmatrix} i & j& k\\ 2& 2& 2\\ 1& -2& 1 \end{vmatrix}$
    $i: 2(1) - 2(-2) = 2 + 4 = 6$
    $j: - (2(1) - 2(1)) = -(2 - 2) = 0$
    $k: 2(-2) - 2(1) = -4 - 2 = -6$
    So vector is $(6, 0, -6)$. Or $(1, 0, -1)$.
    This matches my corrected calculation.

    Wait, let me check $\vec{BC} \times \vec{n}$ again.
    $\vec{BC} = (-2, 1, 4)$
    $\vec{n} = (1, -2, 1)$
    $i: 1 - (-8) = 9$
    $j: -(-2 - 4) = 6$
    $k: 4 - (-2) = 6$? No.
    $k$ term is $(-2)(-2) - (1)(1) = 4 - 1 = 3$.
    Yes, $(9, 6, 3)$.

    So, $\vec{d}_1 = (3, 2, 1)$.
    $\vec{d}_2 = (1, 0, -1)$. (Simplified from 6,0,-6).

    Now, set up the parametric equations.
    Altitude from A (pass through A(1,2,3)):
    $x = 1 + 3t$
    $y = 2 + 2t$
    $z = 3 + t$

    Altitude from B (pass through B(5,3,1)):
    Direction $(1, 0, -1)$.
    $x = 5 + s$
    $y = 3 + 0s = 3$
    $z = 1 - s$

    So, from the B-altitude, since the y-component of the direction is 0, the y-coordinate is constant 3.
    From the A-altitude:
    $x = 1 + 3t$
    $y = 2 + 2t$
    $z = 3 + t$

    Intersection point $(x,y,z)$:
    1. $y_B = 3 \Rightarrow 2 + 2t = 3 \Rightarrow 2t = 1 \Rightarrow t = 1/2$
    2. $x_B = 5 + s \Rightarrow x = 1 + 3(1/2) = 1 + 1.5 = 2.5$
       So $5 + s = 2.5 \Rightarrow s = -2.5$$
    3. $z_B = 1 - s \Rightarrow z = 1 - (-2.5) = 3.5$$
       From A-altitude: $z = 3 + t = 3 + 0.5 = 3.5$$

    So the intersection point is:
    $x = 2.5$$
    $y = 3$
    $z = 3.5$$

    Let's write it as fractions:
    $x = 5/2$$
    $y = 3$
    $z = 7/2$

    Let's double check this result.
    Point $H(5/2, 3, 7/2)$.
    Does it lie on altitude from A?
    $A(1, 2, 3)$. Direction $(3, 2, 1)$.
    $H - A = (2.5 - 1, 3 - 2, 3.5 - 3) = (1.5, 1, 0.5) = 0.5(3, 2, 1)$. Yes, direction matches.
    Does it lie on altitude from B?
    $B(5, 3, 1)$. Direction $(1, 0, -1)$.
    $H - B = (2.5 - 5, 3 - 3, 3.5 - 1) = (-2.5, 0, 2.5) = -2.5(1, 0, -1)$. Yes, direction matches.

    Now, is H the orthocenter? Let's check the altitudes.
    Altitude from A must be perpendicular to BC.
    $\vec{AH} = (1.5, 1, 0.5)$.
    $\vec{BC} = (-2, 1, 4)$.
    Dot product: $1.5(-2) + 1(1) + 0.5(4) = -3 + 1 + 2 = 0$. OK.

    Altitude from B must be perpendicular to AC.
    $\vec{BH} = (-2.5, 0, 2.5)$.
    $\vec{AC} = (2, 2, 2)$.
    Dot product: $-2.5(2) + 0(2) + 2.5(2) = -5 + 0 + 5 = 0$. OK.

    Altitude from C must also be perpendicular to AB.
    $\vec{CH} = H - C = (2.5 - 3, 3 - 4, 3.5 - 5) = (-0.5, -1, -1.5)$.
    $\vec{AB} = (4, 1, -2)$.
    Dot product: $-0.5(4) + (-1)(1) + (-1.5)(-2) = -2 - 1 + 3 = 0$. OK.

    So the orthocenter is indeed $(5/2, 3, 7/2)$.

    Wait, I should double check if my method of finding the intersection of two altitude lines is fully valid. The altitude lines are infinite lines in 3D space. Their intersection defines a point. If this point lies in the plane of the triangle, then it is indeed the orthocenter.
    We verified that the intersection point satisfies the plane equation: $x - 2y + z = 0$.
    Check: $2.5 - 2(3) + 3.5 = 2.5 - 6 + 

# TEXT B
Here's a thinking process to find the orthocenter of triangle $ABC$:

1.  **Understand the Goal:** The objective is to find the coordinates of the orthocenter of the triangle with vertices $A(1,2,3)$, $B(5,3,1)$, and $C(3,4,5)$.

2.  **Define the Orthocenter:** The orthocenter is the point where the three altitudes of a triangle intersect. To find it, I need to find the equations of at least two altitudes and find their intersection point.

3.  **Method Selection:**
    *   **Method 1: Vector/Line Equations.**
        *   Find the vector equation of line $AB$ to define the line containing the side.
        *   Find the direction vector of side $BC$ and side $AC$.
        *   Formulate the altitude from vertex $A$ to side $BC$.
        *   Formulate the altitude from vertex $B$ to side $AC$.
        *   Find the intersection of these two lines.
    *   **Method 2: Vector properties.**
        *   The vector $\vec{HA}$ must be perpendicular to $\vec{BC}$.
        *   The vector $\vec{HB}$ must be perpendicular to $\vec{AC}$.
        *   The vector $\vec{HC}$ must be perpendicular to $\vec{AB}$.
        *   Let $H = (x, y, z)$.
        *   $\vec{HA} = (x-1, y-2, z-3)$.
        *   $\vec{BC} = (3-5, 4-3, 5-1) = (-2, 1, 4)$.
        *   $\vec{HC} = (3-x, 4-y, 5-z)$.
        *   $\vec{HC} \cdot \vec{BC} = 0$. Wait, the altitude from $A$ to $BC$ passes through $A$ and is perpendicular to $BC$. So $\vec{AH} \cdot \vec{BC} = 0$.
        *   However, it's usually easier to find the line through $A$ perpendicular to $BC$. Let's stick to Method 1.

4.  **Step-by-Step Execution (Method 1):**

    *   **Step 1: Find vectors representing the sides.**
        *   $\vec{AB} = B - A = (5-1, 3-2, 1-3) = (4, 1, -2)$.
        *   $\vec{BC} = C - B = (3-5, 4-3, 5-1) = (-2, 1, 4)$.
        *   $\vec{CA} = A - C = (1-3, 2-4, 3-5) = (-2, -2, -2)$.

    *   **Step 2: Equation of the altitude from $A$ to $BC$ (Altitude $h_a$).**
        *   This altitude passes through $A(1,2,3)$.
        *   It is perpendicular to the line segment $BC$.
        *   The vector $\vec{n_1}$ along this altitude is parallel to $\vec{BC}$? No, it is perpendicular to $\vec{BC}$. Wait, I need the *line* representing the altitude.
        *   The altitude line passes through $A$ and has a direction vector perpendicular to the vector $\vec{BC}$? No.
        *   Let's be precise. The altitude is a line. It starts at $A$. The side is $BC$. The altitude is the line passing through $A$ and perpendicular to the line $BC$.
        *   Wait, this is in 3D. The "side $BC$" is a segment in space. The "altitude" is a line in the plane containing $ABC$.
        *   Wait, this is a triangle in *coordinate space*. Is it planar? Let's check collinearity.
        *   Vectors $\vec{AB} = (4,1,-2)$ and $\vec{BC} = (-2,1,4)$ are linearly independent. So $ABC$ forms a triangle (non-collinear vertices). Since any three non-collinear points define a plane, $ABC$ lies in a plane.
        *   The altitude is a line segment within this plane.
        *   So, I need the plane equation containing $A, B, C$ to work in 2D coordinates? Or I can find the direction vector of the altitude line directly.
        *   Actually, it is easier to define the altitude as the line passing through $A$ and perpendicular to the vector $\vec{BC}$ **and** lying in the plane of $ABC$.
        *   Alternatively, since it's a triangle in space, the altitude is the line passing through vertex $A$ and perpendicular to the opposite side $BC$ *within the plane of the triangle*.
        *   Wait, is "perpendicular to $BC$" enough? Yes, geometrically, the line through $A$ perpendicular to the line containing $BC$ is unique. But does this line lie in the plane of the triangle?
        *   In 2D geometry (a triangle), the altitude is perpendicular to the opposite side.
        *   Let's use the property that $H$ is the orthocenter.
        *   Let $H = (x,y,z)$.
        *   $H$ lies on the line passing through $A$ perpendicular to $BC$.
            *   Vector $\vec{AH}$ must be perpendicular to vector $\vec{BC}$.
            *   $(1-x, 2-y, 3-z) \cdot (3-5, 4-3, 5-1) = 0$.
            *   $(1-x, 2-y, 3-z) \cdot (-2, 1, 4) = 0$.
            *   $-2(1-x) + 1(2-y) + 4(3-z) = 0$.
            *   $-2 + 2x + 2 - y + 12 - 4z = 0$.
            *   $2x - y - 4z + 12 = 0$. (Eq 1)
        *   $H$ lies on the line passing through $B$ perpendicular to $AC$.
            *   Vector $\vec{BH}$ must be perpendicular to vector $\vec{AC}$.
            *   $\vec{AC} = (-2, -2, -2)$.
            *   $(5-x, 3-y, 1-z) \cdot (-2, -2, -2) = 0$.
            *   $-2(5-x) - 2(3-y) - 2(1-z) = 0$.
            *   $-10 + 2x - 6 + 2y - 2 + 2z = 0$.
            *   $2x + 2y + 2z - 18 = 0$.
            *   $x + y + z - 9 = 0$. (Eq 2)
        *   $H$ lies on the line passing through $C$ perpendicular to $AB$.
            *   Vector $\vec{CH}$ must be perpendicular to vector $\vec{AB}$.
            *   $\vec{AB} = (4, 1, -2)$.
            *   $(3-x, 4-y, 5-z) \cdot (4, 1, -2) = 0$.
            *   $4(3-x) + 1(4-y) - 2(5-z) = 0$.
            *   $12 - 4x + 4 - y - 10 + 2z = 0$.
            *   $-4x - y + 2z + 6 = 0$.
            *   $4x + y - 2z - 6 = 0$. (Eq 3)

    *   Wait, is the logic correct? "The orthocenter is the intersection of altitudes." An altitude is a line passing through a vertex and perpendicular to the opposite side *in the plane of the triangle*.
    *   However, the condition "$\vec{AH} \cdot \vec{BC} = 0$" ensures that the vector $AH$ is perpendicular to vector $BC$.
    *   Does this guarantee that $H$ lies in the plane of the triangle?
    *   Yes, because the orthocenter is defined in the plane. If we are working in 3D, the altitude is a line segment in the plane.
    *   However, there is a subtlety. In 3D, a point $H$ might be such that $\vec{AH} \perp \vec{BC}$ and $\vec{BH} \perp \vec{AC}$. Does this uniquely identify the orthocenter?
   . If we are strictly in 2D (plane geometry), the equations must ensure the point lies in the plane. If we solve the system of 3 linear equations (one for each altitude condition), do we get the 3D point?
   . The orthocenter is a single point.
   . However, I am solving $2x - y - 4z + 12 = 0$, $x+y+z-9=0$, and $4x + y - 2z - 6 = 0$. This is a system of 3 linear equations. It will have a unique solution for $(x,y,z)$ (assuming the normals are not coplanar). This solution represents a point in space.
    *   Is this point guaranteed to be the orthocenter? The orthocenter lies in the plane of the triangle. The conditions $\vec{AH} \perp \vec{BC}$ and $\vec{BH} \perp \vec{AC}$ are necessary conditions for $H$ to be the orthocenter.
    *   Is there a case where $\vec{AH} \perp \vec{BC}$ and $\vec{BH} \perp \vec{AC}$ is satisfied by points *not* in the plane $ABC$?
    *   Let's check. Let $P$ be the orthocenter. Then $\vec{AP} \perp \vec{BC}$ and $\vec{BP} \perp \vec{AC}$.
    *   Since the triangle is planar, the altitude line passes through $A$ and is perpendicular to $BC$. This line lies in the plane $ABC$.
    *   So, yes, the solution to the system will be the orthocenter. The reason is that the orthocenter must satisfy these perpendicularity conditions.
    *   The only potential issue is if the "perpendicular" condition is defined in 3D space without restricting to the plane. But since the vertices define a plane, the altitude lies in that plane.
    *   Wait, if we just take the equations $\vec{AH} \cdot \vec{BC} = 0$ etc., we are finding a point $H$ that makes these dot products zero. Is it possible such a point doesn't lie in the plane?
    *   Let's verify with the plane equation.
    *   The plane passing through $A(1,2,3), B(5,3,1), C(3,4,5)$.
    *   Find the normal vector to the plane. $\vec{n} = \vec{AB} \times \vec{BC}$.
    *   $\vec{AB} = (4, 1, -2)$
    *   $\vec{BC} = (-2, 1, 4)$
    *   $\vec{AB} \times \vec{BC} = \begin{vmatrix} \mathbf{i} & \mathbf{j} & \mathbf{k} \\ 4 & 1 & -2 \\ -2 & 1 & 4 \end{vmatrix}$
    *   $= \mathbf{i}(4 - (-2)) - \mathbf{j}(16 - 4) + \mathbf{k}(4 - (-2))$
    *   $= \mathbf{i}(6) - \mathbf{j}(12) + \mathbf{k}(6) = (6, -12, 6)$.
    *   Simplifying, normal vector $\vec{n} = (1, -2, 1)$.
    *   Plane equation: $1(x) - 2(y) + 1(z) + D = 0$.
    *   Plug in $A(1,2,3)$: $1 - 4 + 3 + D = 0 \implies 0 + D = 0 \implies D=0$.
    *   So plane equation is $x - 2y + z = 0$. Let's check $B$: $5 - 6 + 1 = 0$. Check $C$: $3 - 8 + 5 = 0$. Correct.
    *   Any point $(x,y,z)$ in this plane satisfies $x - 2y + z = 0$.
    *   Our system of equations from the dot products will give us a point $(x,y,z)$. We should check if this point satisfies the plane equation.
    *   If the solution to the system satisfies the plane equation, then we are good.
    *   Let's calculate the solution to the system:
        1.  $2x - y - 4z = -12$
        2.  $x + y + z = 9$
        3.  $4x + y - 2z = 6$

    *   Add (1) and (3):
        $(2x - y - 4z) + (4x + y - 2z) = -12 + 6$
        $6x - 6z = -6$
        $x - z = -1 \implies x = z - 1$.

    *   From (2): $x + y + z = 9$.
        Substitute $x = z - 1$: $(z-1) + y + z = 9 \implies 2z + y = 10 \implies y = 10 - 2z$.

    *   Now check the plane equation $x - 2y + z = 0$.
        Substitute $x$ and $y$:
        $(z-1) - 2(10 - 2z) + z = 0$?
        $z - 1 - 20 + 4z + z = 0$
        $6z - 21 = 0 \implies z = 3.5$.
        Wait, $6z - 21 = 0$ gives $z = 3.5$.
        Wait, does the solution satisfy the plane equation?
        Let's solve for $x, y, z$ first.
        From $x = z - 1$ and $y = 10 - 2z$.
        From (2): $(z-1) + (10-2z) + z = 9 \implies -1 + 10 = 9$. This is an identity? No.
        Let's re-add (1) and (3).
        (1) $2x - y - 4z = -12$
        (3) $4x + y - 2z = 6$
        Sum: $6x - 6z = -6 \implies x - z = -1$. Correct.

        From (2): $x + y + z = 9$.
        We have $x = z - 1$.
        Substitute into (2): $(z-1) + y + z = 9 \implies y + 2z = 10 \implies y = 10 - 2z$.
        Substitute $x$ and $y$ into (1) to check consistency:
        $2(z-1) - (10-2z) - 4z = -12$
        $2z - 2 - 10 + 2z - 4z = -12$
        $-12 = -12$. Consistent.

        So we have $y = 10 - 2z$ and $x = z - 1$. We have a free parameter $z$.
        This implies that the intersection of the conditions "perpendicular to $BC$ from $A$" and "perpendicular to $AC$ from $B$" defines a line (the altitude line is a line), not a unique point yet?
        Wait, altitude lines are lines in 2D. In 3D, "altitude from A to BC" is the line through A perpendicular to the line BC?
        No, the altitude is a line *segment*. It lies in the plane.
        The condition "line passing through A is perpendicular to BC" is NOT unique if we don't restrict it to the plane. In 3D, the set of lines through A perpendicular to line BC is a whole plane (a normal plane). Wait, no. The vector perpendicular to $\vec{BC}$ is a whole plane. The line through A perpendicular to $\vec{BC}$ in 3D is not unique?
        Wait, $\vec{AH}$ is a vector from $A$ to $H$.
        If we just say $\vec{AH} \cdot \vec{BC} = 0$, that means $H$ lies on the plane passing through $A$ with normal $\vec{BC}$.
        But the altitude is a *line*. The line containing the altitude is the intersection of the plane through $A$ perpendicular to $BC$, and the plane containing $A, B, C$.
        So to find the point, I need the intersection of:
        1. Plane through A normal to BC.
        2. Plane through B normal to AC.
        3. Plane through C normal to AB.
        Actually, the altitude from $A$ is a line segment in the plane of the triangle.
        So, the line passing through $A$ perpendicular to $BC$ in the plane of $ABC$.
        Let's find the equation of the altitude line in the plane.
        This is equivalent to solving the system:
        $x - 2y + z = 0$ (Plane of triangle)
        AND $\vec{AH} \cdot \vec{BC} = 0$.
        AND $\vec{BH} \cdot \vec{AC} = 0$.
        Or we can find the intersection of the "altitude plane" (plane through vertex perpendicular to opposite side) with the "plane of the triangle".

    *   **Revised Strategy:**
        Let $H = (x,y,z)$.
        1.  $H$ must lie in the plane of $\triangle ABC$.
        2.  $\vec{AH} \cdot \vec{BC} = 0$.
        3.  $\vec{BH} \cdot \vec{AC} = 0$.
        (Or 3rd altitude condition).
        Solving these 3 equations will give the coordinates.

        Let's verify this is the correct system.
        $H$ is the orthocenter, which lies in the plane.
        The vector $\vec{AH}$ must be perpendicular to the vector $\vec{BC}$ (since the altitude is perpendicular to the side).
        The vector $\vec{BH}$ must be perpendicular to $\vec{AC}$.

        So we have:
        1. Plane eq: $x - 2y + z = 0$.
        2. $\vec{AH} \cdot \vec{BC} = 0$:
            $\vec{BC} = (-2, 1, 4)$.
            $\vec{AH} = (x-1, y-2, z-3)$.
            $-2(x-1) + 1(y-2) + 4(z-3) = 0$
            $-2x + 2 + y - 2 + 4z - 12 = 0$
            $-2x + y + 4z - 12 = 0$ (Wait, $2 + -2 -12 = -12$. Yes).
            $2x - y - 4z + 12 = 0$. (Eq 1)

        3. $\vec{BH} \cdot \vec{AC} = 0$:
            $\vec{AC} = (-2, -2, -2)$.
            $\vec{BH} = (x-5, y-3, z-1)$.
            $-2(x-5) - 2(y-3) - 2(z-1) = 0$
            $-2x + 10 - 2y + 6 - 2z + 2 = 0$
            $-2x - 2y - 2z + 18 = 0$
            $x + y + z - 9 = 0$. (Eq 2)

        4. $\vec{CH} \cdot \vec{AB} = 0$:
            $\vec{AB} = (4, 1, -2)$.
            $\vec{CH} = (x-3, y-4, z-5)$.
            $4(x-3) + 1(y-4) - 2(z-5) = 0$
            $4x - 12 + y - 4 - 2z + 10 = 0$
            $4x + y - 2z - 6 = 0$. (Eq 3)

        So the system is:
        (I) $x - 2y + z = 0$
        (II) $2x - y - 4z = -12$
        (III) $4x + y - 2z = 6$

        Note: Eq II comes from altitude condition. Eq III from another altitude condition.
        Wait, I have 3 equations now.
        Eq I is the plane constraint.
        Eq II and Eq III are perpendicularity constraints.
        Wait, is Eq II and Eq III enough?
        Let's solve Eq II and Eq III first.
        (II) + (III): $6x - 6z = -6 \implies x - z = -1$.
        From Eq II: $y = 2x + 12 - 4z$.
        Substitute $x = z-1$:
        $y = 2(z-1) + 12 - 4z = 2z - 2 + 12 - 4z = 10 - 2z$.

        Now check if we need the plane constraint Eq I?
        Let's check if the solution $(x,y,z)$ satisfies Eq I.
        $x - 2y + z = (z-1) - 2(10-2z) + z$
        $= z - 1 - 20 + 4z + z$
        $= 6z - 21$.
        This is not zero unless $z = 3.5$.
        So, the intersection of the "altitude lines" (perpendicularity conditions) is a line in 3D?
        Wait. In 3D, "altitude" usually refers to the line in the plane.
        My approach was to set up conditions $\vec{AH} \cdot \vec{BC} = 0$, etc. These conditions define planes.
        The intersection of these planes is the locus of points where the vector from the vertex is perpendicular to the opposite side.
        The altitude is the line segment in the plane of the triangle.
        So, the orthocenter is the intersection of the *line* in the plane passing through $A$ and perpendicular to $BC$, and the *line* in the plane passing through $B$ and perpendicular to $AC$.
        So, my system must include the plane equation $x - 2y + z = 0$ (which is redundant if I have two perpendicularity conditions, because the intersection of two planes perpendicular to the sides will generally intersect in a line parallel to the triangle's normal? No.)

        Let's rethink.
        We want to find $H(x,y,z)$.
        $H$ is in the plane of $ABC$: $x - 2y + z = 0$.
        $\vec{AH} \perp \vec{BC}$.
        $\vec{BH} \perp \vec{AC}$.
        Since we have 3 variables and 3 equations, this determines $H$.

        Let's verify the equations again.
        Plane: $x - 2y + z = 0$.
        Altitude A (perp to BC): $-2(x-1) + (y-2) + 4(z-3) = 0 \implies -2x + y + 4z - 12 = 0 \implies 2x - y - 4z + 12 = 0$.
        Altitude B (perp to AC): $-2(x-5) - 2(y-3) - 2(z-1) = 0 \implies -x - y - z + 9 = 0 \implies x + y + z - 9 = 0$.
        Wait, $\vec{AC} = (-2, -2, -2)$, which is parallel to $(1, 1, 1)$.
        Let's use normal $(1, 1, 1)$.
        $\vec{AH} \cdot (1, 1, 1) = 0$.
        $(x-1) + (y-2) + (z-3) = 0 \implies x + y + z = 6$.
        Wait, $\vec{AC}$ is $( -2, -2, -2)$.
        $\vec{BH} \cdot (1, 1, 1) = 0$.
        $(x-5) + (y-3) + (z-1) = 0 \implies x + y + z = 9$.
        Wait, $\vec{AC}$ is $C - A = (3-1, 4-2, 5-3) = (2, 2, 2)$.
        My previous calculation: $\vec{AC} = A - C = (-2, -2, -2)$. Direction matters for dot product but not for perpendicularity.
        Let's recalculate carefully.
        $A = (1,2,3)$
        $B = (5,3,1)$
        $C = (3,4,5)$

        $\vec{AB} = (4, 1, -2)$
        $\vec{BC} = (-2, 1, 4)$
        $\vec{AC} = (2, 2, 2)$ (Note: $C-A$)

        Plane equation calculation:
        $\vec{AB} \times \vec{BC}$:
        $i(4-(-2)) = 6$
        $-(1(-2) - (-2)(4)) = -(-2+8) = -6$
        $k(4(1) - 1(-2)) = 4 - (-2) = 6$ (Wait, let me recompute cross product).
        $\vec{AB} = (4, 1, -2)$
        $\vec{BC} = (-2, 1, 4)$
        $\vec{n} = (1, -2, 1)$. Wait, check this.
        $i(4*4 - (-2)*1) = 16+2=18$. No.
        Cross product:
        $x = AB_y * BC_z - AB_z * BC_y = 1*4 - (-2)*1 = 4 + 2 = 6$.
        $y = -(AB_x * BC_z - AB_z * BC_x) = -(4*4 - (-2)*(-2)) = -(16 - 4) = -12$.
        $z = AB_x * BC_y - AB_y * BC_x = 4*1 - 1*(-2) = 4 + 2 = 6$.
        Vector is $(6, -12, 6)$, or $(1, -2, 1)$.
        So normal is $(1, -2, 1)$.
        Equation: $1(x) - 2(y) + 1(z) = D$.
        $A(1,2,3): 1 - 4 + 3 = 0$.
        $B(5,3,1): 5 - 6 + 1 = 0$.
        $C(3,4,5): 3 - 8 + 5 = 0$.
        Plane: $x - 2y + z = 0$.

        Now orthocenter $H(x,y,z)$.
        Altitude from A to BC is a line passing through A perpendicular to BC.
        Since $H$ is on this altitude, $\vec{AH} \cdot \vec{BC} = 0$.
        $\vec{BC} = (-2, 1, 4)$.
        $\vec{AH} = (x-1, y-2, z-3)$.
        Dot product: $-2(x-1) + 1(y-2) + 4(z-3) = 0$.
        $-2x + 2 + y - 2 + 4z - 12 = 0$.
        $-2x + y + 4z - 12 = 0$.
        $2x - y - 4z + 12 = 0$. (A)

        Altitude from B to AC is a line passing through B perpendicular to AC.
        $\vec{AC} = (2, 2, 2)$ or $(1, 1, 1)$.
        $\vec{BH} = (x-5, y-3, z-1)$.
        Dot product: $1(x-5) + 1(y-3) + 1(z-1) = 0$.
        $x - 5 + y - 3 + z - 1 = 0$.
        $x + y + z - 9 = 0$. (B)

        Wait, altitude from B to AC is in the plane of triangle.
        Is this condition $\vec{BH} \cdot \vec{AC} = 0$ sufficient?
        This condition says $H$ lies in a plane passing through B perpendicular to AC.
        The altitude is the intersection of this plane and the plane of the triangle.
        Similarly, altitude from C to AB is intersection of plane through C perp to AB and plane of triangle.
        The orthocenter is the intersection of these three lines.
        Actually, since $H$ must be in the plane of the triangle, we can just use the plane equation.
        However, the condition $\vec{AH} \cdot \vec{BC} = 0$ defines a plane perpendicular to BC through A.
        If we intersect the plane of the triangle with this plane, we get the altitude line.
        Similarly for B.
        So if I solve the system of plane equations:
        1. $x - 2y + z = 0$ (Plane of triangle)
        2. $-2x + y + 4z = 12$ (Plane through A perp to BC)
        3. $x + y + z = 9$ (Plane through B perp to AC)

        Wait, is this correct?
        Let's check the dot product again for the altitude from B.
        $\vec{AC} = (2, 2, 2)$.
        $(x-5)(2) + (y-3)(2) + (z-1)(2) = 0$
        $2x - 10 + 2y - 6 + 2z - 2 = 0$
        $2x + 2y + 2z - 18 = 0 \implies x+y+z-9=0$. Correct.

        So we have three linear equations:
        1. $x - 2y + z = 0$
        2. $-2x + y + 4z = 12$
        3. $x + y + z = 9$

        Wait, the altitude from C should also satisfy this. Let's check.
        $\vec{AB} = (4, 1, -2)$.
        $\vec{CH} \cdot \vec{AB} = 0$.
        $\vec{CH} = (x-3, y-4, z-5)$.
        $4(x-3) + 1(y-
