# Problem
user
In triangle $ABC,$ points $D$ and $E$ are on $\overline{AB}$ and $\overline{AC},$ respectively, and angle bisector $\overline{AT}$ intersects $\overline{DE}$ at $F.$  If $AD = 1,$ $DB = 3,$ $AE = 2,$ and $EC = 4,$ compute $\frac{AF}{AT}.$

[asy]
unitsize(1 cm);

pair A, B, C, D, E, F, T;

B = (0,0);
C = (5,0);
A = intersectionpoint(arc(B,4,0,180),arc(C,6,0,180));
D = interp(A,B,1/4);
E = interp(A,C,2/6);
T = extension(A, incenter(A,B,C), B, C);
F = extension(A, T, D, E);

draw(A--B--C--cycle);
draw(A--T);
draw(D--E);

label("$A$", A, N);
label("$B$", B, SW);
label("$C$", C, SE);
label("$D$", D, W);
label("$E$", E, NE);
label("$F$", F, SW);
label("$T$", T, S);
[/asy]
Please reason step by step, and put your final answer within \boxed{}.
assistant
<think>


# Right answer
\frac{5}{18}

# TEXT A
The problem asks for the ratio $AF/AT$ in a specific configuration of points in a triangle.

Let's summarize the given information:
- Triangle $ABC$.
- $D$ is on $\overline{AB}$ such that $AD = 1$ and $DB = 3$. So $AB = AD + DB = 1 + 3 = 4$.
- $E$ is on $\overline{AC}$ such that $AE = 2$ and $EC = 4$. So $AC = AE + EC = 2 + 4 = 6$.
- $T$ is the intersection of the angle bisector of $\angle A$ with the side $\overline{BC}$. Wait, let me check the problem description again.
  - "angle bisector $\overline{AT}$ intersects $\overline{BC}$ at $T$." Or is $T$ the foot of the angle bisector on the opposite side? The diagram shows $T$ on $BC$. The text says "angle bisector $\overline{AT}$". Usually, this means the segment from $A$ to the opposite side $BC$. Let's re-read carefully. "angle bisector $\overline{AT}$ intersects $\overline{DE}$ at $F$." And the diagram shows $T$ on $BC$. Wait, the problem statement doesn't explicitly define $T$ as the intersection with $BC$. It says "angle bisector $\overline{AT}$". Usually, $T$ lies on $BC$ because it's a standard notation for the foot of the angle bisector on the third side, but strictly speaking, it just says $AT$ is the angle bisector. Let's check the context. If $T$ is just a point on the bisector ray, the ratio $AF/AT$ is not unique unless $T$ is a specific point. However, usually in such geometry problems involving cevians, $T$ is the intersection with the opposite side. Looking at the diagram and typical notation, $T$ is the point where the angle bisector intersects the side $BC$. Let's assume $T$ is on $BC$. The text says "$T$ is on $\overline{BC}$" implicitly or explicitly? Let's check the Asymptote code.
  `T = extension(A, incenter(A,B,C), B, C);` - This code explicitly says $T$ is the intersection of the angle bisector (ray starting at A through incenter) with the line containing $B$ and $C$ (side $BC$). So yes, $T$ is on $BC$.

We need to compute $\frac{AF}{AT}$.
Let $A$ be the vertex, $AT$ be the angle bisector intersecting $BC$ at $T$.
$D$ is on $AB$, $E$ is on $AC$.
$F$ is the intersection of the angle bisector $AT$ with the segment $DE$.
Wait, does $AT$ pass through $F$?
The angle bisector $\overline{AT}$ is a line segment. $F$ is the intersection of $AT$ and $DE$. So $F$ lies on $AT$.
Wait, if $F$ lies on $AT$ and $F$ lies on $DE$, then $F$ is the intersection point.
The question asks for $AF/AT$. This is a ratio of lengths along the angle bisector.
Let's denote $A$ as the origin of the cevian. $T$ is on $BC$. $F$ is on $DE$ and on $AT$.
So $A, F, T$ are collinear in that order.
Wait, the diagram shows $A$ at top, $B, C$ at bottom. $AT$ is the bisector. $F$ is intersection with $DE$.
But wait, usually $F$ is defined by Ceva's theorem or similar ratios.
Let's check the order of points. $A, F, T$ are collinear.
Is $F$ between $A$ and $T$? $D$ is on $AB$, $E$ is on $AC$. The segment $DE$ connects the two sides.
The angle bisector $AT$ starts at $A$. $D$ and $E$ are on $AB$ and $AC$.
Usually $D$ and $E$ are "between" $A$ and $B/C$.
$AD=1, DB=3 \implies AD = 1/4 AB$.
$AE=2, EC=4 \implies AE = 1/3 AC$.
$AB = 4$, $AC = 6$.
The segment $DE$ divides the triangle $ABC$.
The angle bisector $AT$ cuts $DE$ at $F$.
Since $AD/AB \neq AE/AC$, $DE$ is not parallel to $BC$.
Wait, $AD/AB = 1/4$. $AE/AC = 2/6 = 1/3$.
So $DE$ is not parallel to $BC$.
Also $AD < AE \cdot \frac{AB}{AC}$? No, $AD=1, AC=6 \implies AD/AC = 1/6$. $AE=2, AB=4 \implies AE/AB = 1/2$.
$AD/AB = 1/4$. $AE/AC = 1/3$.
So $AD/AB \neq AE/AC$.

Let's place coordinates or use ratios.
We are asked for $\frac{AF}{AT}$.
This suggests a relation involving the lengths $AD$ and $AE$ or the ratios of segments cut on the sides.
Let's use the vector approach or similar triangles or mass points?
Actually, since $A, F, T$ are collinear, we can use the property of the angle bisector theorem.
Let's set up a coordinate system or use ratios.
Let the lengths $AB=c, AC=b, BC=a$.
Here $c=4, b=6$.
$AD=1$, so $D$ divides $AB$ in ratio $1:3$.
$AE=2$, so $E$ divides $AC$ in ratio $2:4 = 1:2$.
Let $\vec{A}$ be the origin.
$\vec{D} = \frac{1}{4} \vec{B}$.
$\vec{E} = \frac{2}{6} \vec{C} = \frac{1}{3} \vec{C}$.
The point $F$ lies on the segment $DE$. So $\vec{F} = (1-t) \vec{D} + t \vec{E}$ for some $t \in [0,1]$.
The point $T$ lies on the angle bisector of $A$.
The point $A$ is the origin. The direction of $T$ is along the angle bisector of $\angle BAC$.
The condition is that $F$ lies on $AT$. So $\vec{F}$ is collinear with $\vec{T}$.
Wait, we need to find $F$ on $DE$ and $T$ on $BC$.
Actually, we need $F$ to be the intersection of the angle bisector $AT$ and the segment $DE$.
We need the ratio $AF/AT$.
This implies $F$ lies on the segment $AT$.
Let's verify if $F$ is between $A$ and $T$.
Since $D, E$ are on $AB, AC$ and $F$ is on $DE$, $F$ is inside the triangle $ABC$.
The angle bisector $AT$ goes from $A$ to $T$ on $BC$.
So $A, F, T$ are in order from vertex to base. Thus $AF < AT$ is possible.
Wait, $D$ and $E$ are on $AB$ and $AC$. $AD=1, DB=3$. $AE=2, EC=4$.
$AD = \frac{1}{4} c$.
$AE = \frac{1}{3} b$.
$D$ is on $AB$, $E$ is on $AC$.
Consider the coordinates. Let $A$ be at origin $(0,0)$.
Since we need the ratio $AF/AT$, which are lengths along a line, we can parameterize the angle bisector line.
Let the direction of $AB$ be along the x-axis? Or better, use vectors.
Let the angle bisector direction vector be $\mathbf{u}$.
$T$ is on $BC$, so $\vec{T} = \lambda \mathbf{u}$ for some $\lambda$.
$F$ is on $BC$? No, $T$ is on $BC$. $F$ is on $DE$.
Wait, the problem states "$AT$ intersects $DE$ at $F$".
This means $F$ is the intersection of the ray from $A$ bisecting $\angle A$ with the segment $DE$.
Also $T$ is the intersection of the angle bisector with $BC$.
So $A, F, T$ are collinear.
The problem is to find $AF/AT$.
Let's denote $AF = k \cdot AT$. Or rather, find the ratio $AF/AT$.
Let $\vec{F} = \mu \vec{T}$, so we want $\mu$.
Or let's think about the position of $F$ on $DE$ and $T$ on $BC$.
Let $AB$ lie on the x-axis? No, general triangle.
Let's use the property of the angle bisector.
$T$ is the point on $BC$ such that $BT/TC = AB/AC = c/b = 4/6 = 2/3$.
Let's place $A$ at the origin $(0,0)$.
We can express $B$ and $C$ as vectors.
$\vec{B}$ and $\vec{C}$ are vectors from $A$.
$T$ is on the bisector of $\angle A$. The vector $\vec{AT}$ lies along the angle bisector.
The ratio $BT/TC = c/b = 2/3$.
Since $T$ divides $BC$ in ratio $2:3$, we can write $\vec{T} = \frac{3\vec{B} + 2\vec{C}}{3+2} = \frac{3\vec{B} + 2\vec{C}}{5}$.
Wait, section formula: $T$ divides $BC$ in ratio $c:b$.
So $\vec{T} = \frac{b\vec{B} + c\vec{C}}{b+c}$.
Here $b=AC, c=AB$.
Given $AB=4, AC=6$. So $c=4, b=6$.
$T$ divides $BC$ in ratio $c:b = 4:6 = 2:3$.
So $\vec{T} = \frac{6\vec{B} + 4\vec{C}}{6+4} = \frac{3\vec{B} + 2\vec{C}}{5}$.
Now, let's consider $F$.
$F$ lies on the segment $DE$.
$\vec{D} = \frac{AD}{AB} \vec{B} = \frac{1}{4} \vec{B}$.
$\vec{E} = \frac{AE}{AC} \vec{C} = \frac{2}{6} \vec{C} = \frac{1}{3} \vec{C}$.
$F$ lies on $DE$. So $\vec{F} = (1-x)\vec{D} + x\vec{E}$ for some $x$.
Also $F$ lies on $AT$.
The vector $\vec{AT}$ is along the angle bisector direction.
The angle bisector direction is the unit vector sum of normalized sides? No, the direction vector is just along the line $AT$.
Let's use a coordinate system where the angle bisector is the x-axis.
Wait, simpler approach: Use affine combinations or Menelaus theorem?
Actually, $F$ is the intersection of $AT$ and $DE$.
$D, F, E$ are collinear.
$A, F, T$ are collinear.
We can apply Menelaus theorem in triangle $ABT$? Or triangle $AC$?
Maybe simpler to use vectors.
Let $\vec{u} = \vec{AB}$ and $\vec{v} = \vec{AC}$.
Then $\vec{D} = \frac{1}{4} \vec{u}$, $\vec{E} = \frac{1}{3} \vec{v}$.
The vector $\vec{T}$ is along the angle bisector of $\angle A$.
Since $T$ lies on $BC$, and $T$ divides $BC$ in ratio $2:3$, we have $\vec{T} = \frac{3\vec{B} + 2\vec{C}}{5} = \frac{3}{5} \vec{u} + \frac{2}{5} \vec{v}$ (assuming origin at A).
Wait, this vector $\vec{T}$ lies along the angle bisector?
Let's check if $\vec{T}$ lies on the angle bisector of $\angle A$.
In a triangle, the angle bisector $AT$ intersects $BC$ at $T$.
The condition for $T$ to be on the angle bisector is that $T$ divides $BC$ in the ratio of the lengths of the adjacent sides.
$BT / TC = AB / AC = 4/6 = 2/3$.
So $T = \frac{3B + 2C}{5}$.
Wait, $\vec{T}$ relative to $A$ is $\frac{3}{5} \vec{u} + \frac{2}{5} \vec{v}$?
This would imply $AT$ passes through $T$.
However, the vector from $A$ to $T$ is $\vec{AT} = \vec{T}$ (since $A$ is origin).
Is this vector $\vec{AT}$ collinear with the angle bisector direction?
The angle bisector direction is a vector $\mathbf{d}$ such that it bisects the angle between $\vec{u}$ and $\vec{v}$.
Actually, the position vector of $T$ is $\frac{3\vec{B} + 2\vec{C}}{5}$.
But $\vec{B}$ and $\vec{C}$ are not necessarily symmetric. The angle bisector of $\angle A$ passes through $T$ on $BC$ only if $BT/TC = AB/AC$.
Wait, I just derived that $T$ divides $BC$ in ratio $2:3$ from the angle bisector theorem.
This implies that the vector $\vec{AT}$ is indeed the vector to the point $T$.
Let's verify: The line $BC$ is the set of points $S$ such that $S = (1-t)B + tC$.
For $T$, we have $T = \frac{3}{5}B + \frac{2}{5}C$.
Since $\vec{AB}$ and $\vec{AC}$ are vectors from $A$, let's denote position vectors as $B$ and $C$.
The vector $\vec{AT}$ is $\vec{t} = \frac{3}{5}\vec{B} + \frac{2}{5}\vec{C}$.
Is this vector parallel to the angle bisector?
Yes, because the point $T$ is defined as the intersection of the angle bisector with $BC$.
Wait, this assumes that $T$ is the point on $BC$ such that $BT/TC = c/b$.
The angle bisector theorem states exactly this.
So yes, $\vec{AT} = \frac{3}{5}\vec{AB} + \frac{2}{5}\vec{AC}$.
Wait, let's check if this vector is along the angle bisector.
The vector sum $c\vec{AC} + b\vec{AB}$ is not along the bisector in general unless the triangle is isosceles or something.
Wait, the angle bisector vector is proportional to $\frac{\vec{AC}}{|\vec{AC}|} + \frac{\vec{AB}}{|\vec{AB}|}$.
Let's check.
Let $\vec{AB} = \mathbf{b}$ and $\vec{AC} = \mathbf{c}$ (using lower case for lengths). Here $|\mathbf{b}|=4, |\mathbf{c}|=6$.
Angle bisector direction vector $\mathbf{w} = \frac{\mathbf{b}}{4} + \frac{\mathbf{c}}{6}$.
The point $T$ is the intersection of the angle bisector with the segment $BC$.
So $\vec{AT}$ should be proportional to $\mathbf{w}$.
Also, $T$ lies on $BC$, so $\vec{AT} = (1-t)\vec{AB} + t\vec{AC}$.
Substituting $T$ on $BC$:
$\vec{AT} = \frac{3}{5}\vec{B} + \frac{2}{5}\vec{C}$ (as derived from $BT/TC = 2/3$).
Wait, let's verify the coefficients.
$T = \frac{3B + 2C}{5}$.
This means $T$ divides $BC$ in ratio $BT:TC = 2:3$ ? No.
If $T = \frac{3B + 2C}{5}$, then $T = \frac{3}{5}B + \frac{2}{5}C$.
This corresponds to $\frac{1}{1-\lambda} T = B$? No.
Standard section formula: If $P$ divides $BC$ in ratio $m:n$, then $\vec{P} = \frac{n\vec{B} + m\vec{C}}{m+n}$.
So here $T = \frac{3\vec{B} + 2\vec{C}}{5}$ implies $m:n = 2:3$.
Wait, ratio is $\frac{\text{dist}(T,C)}{\text{dist}(T,B)} = \frac{2}{3}$.
But angle bisector theorem says $\frac{BT}{TC} = \frac{AB}{AC} = \frac{4}{6} = \frac{2}{3}$.
So $BT/TC = 2/3$. This means $T$ is closer to $B$ than to $C$.
Let's recheck: $\frac{BT}{TC} = \frac{c}{b} = \frac{4}{6} = \frac{2}{3}$.
So $T$ divides $BC$ such that $BT : TC = 2 : 3$.
The formula for $T$ dividing $BC$ in ratio $m:n$ (where $m$ is part from $B$ side, $n$ from $C$ side, i.e., distance to $C$ / distance to $B$ is $m/n$? No, usually ratio $m:n$ means $BT:TC$).
So $\vec{T} = \frac{n\vec{B} + m\vec{C}}{m+n}$.
Here $BT/TC = 2/3$. So $m=2, n=3$ ? No.
$BT/TC = 2/3 \implies 3 BT = 2 TC \implies 3 \vec{T} - 3 \vec{B} = 2 \vec{C} - 2 \vec{T}$. No.
Using sections formula: $\vec{T} = \frac{3 \vec{B} + 2 \vec{C}}{3+2} = \frac{3\vec{B} + 2\vec{C}}{5}$.
Wait, if $T$ is closer to $B$, then the weight of $C$ should be smaller.
$BT/TC = 2/3$. $T$ is closer to $C$? No, $BT$ is smaller. So $T$ is closer to $B$.
Wait, $AB=4, AC=6$. The bisector hits $BC$ closer to the shorter side.
Since $AC > AB$, $T$ is closer to $B$.
So $BT < TC$.
$BT/TC = 4/6 = 2/3 < 1$. Yes.
So the coefficient of $B$ in the section formula should be larger than coefficient of $C$?
Wait, if ratio $BT:TC = 2:3$, then $T$ is closer to $B$? No.
$B-T-C$.
$BT = \frac{2}{5} BC$. $TC = \frac{3}{5} BC$.
So $T$ is closer to $B$.
Let's check weights:
$\vec{T} = \frac{3\vec{B} + 2\vec{C}}{5}$.
Distance from $B$: $|\vec{T} - \vec{B}| = |\frac{3\vec{B} + 2\vec{C}}{5} - \frac{5\vec{B}}{5}| = |\frac{-2\vec{B} + 2\vec{C}}{5}| = \frac{2}{5} BC$.
Distance from $C$: $|\vec{T} - \vec{C}| = |\frac{3\vec{B} + 2\vec{C}}{5} - \frac{5\vec{C}}{5}| = |\frac{3\vec{B} - 3\vec{C}}{5}| = \frac{3}{5} BC$.
So $BT = \frac{2}{5} BC$ and $TC = \frac{3}{5} BC$.
Thus $BT/TC = 2/3$.
But earlier I said $BT/TC = AB/AC = 4/6 = 2/3$.
This matches.
Wait, is $\vec{T} = \frac{3\vec{B} + 2\vec{C}}{5}$ correct?
Let's check: $T$ is closer to $B$ (distance 2/5). The weight of $B$ is 3/5.
Wait, usually $\vec{P} = \frac{n \vec{X} + m \vec{Y}}{m+n}$ where ratio $XP:PY = m:n$.
Here $XP:PY = 2:3$ ($BT:TC$).
So $X=B, Y=C, P=T$.
$\vec{T} = \frac{3 \vec{B} + 2 \vec{C}}{3+2}$.
So the coefficient of $B$ is $3/(2+3) = 3/5$ and coefficient of $C$ is $2/5$.
Wait, the ratio is $BT/TC = 2/3$.
So $\vec{T} = \frac{3 \vec{B} + 2 \vec{C}}{5}$.
This implies $T$ is closer to $C$?
Let's visualize. $B$ is at 0, $C$ is at 5.
$T = \frac{3(0) + 2(5)}{5} = 2$.
So $T$ is at 2. $B$ is at 0. $C$ is at 5.
Distance $BT = 2$. Distance $TC = 3$.
$BT/TC = 2/3$.
This matches.
Wait, but $AB=4, AC=6$. The angle bisector property says $BT/TC = AB/AC = 4/6 = 2/3$.
So $BT = (2/5) BC$.
Wait, in my calculation above with weights, I got $BT = 2/5 BC$.
So the coefficient of $C$ is $3/5$? No.
Let's re-calculate:
$T = \frac{3B + 2C}{5}$.
$T - B = \frac{2(C-B)}{5}$. Magnitude is $\frac{2}{5} BC$. So $BT = \frac{2}{5} BC$.
$C - T = \frac{3(C-B)}{5}$. Magnitude is $\frac{3}{5} BC$. So $TC = \frac{3}{5} BC$.
$BT/TC = (2/5) / (3/5) = 2/3$.
But we need $BT/TC = AB/AC = 4/6 = 2/3$.
Wait, angle bisector theorem: $BT/TC = c/b$.
Here $c=4, b=6$. So $BT/TC = 4/6 = 2/3$.
So my derived ratio $BT/TC = 2/3$ is correct.
But wait, in my formula check $BT = 2/5 BC$.
This means $BT$ is the segment on the side $AB$? No, $T$ is on $BC$.
Wait, the length of side $AB$ is $c=4$. The length of side $AC$ is $b=6$.
The ratio $BT/TC = c/b = 2/3$.
My calculation gave $BT = \frac{2}{5} BC$ and $TC = \frac{3}{5} BC$.
This implies $BT/TC = 2/3$.
Wait, but the weights used were 3 and 2.
If $BT/TC = 2/3$, then $3 BT = 2 TC$.
So $T$ divides $BC$ in ratio $2:3$.
Then the section formula for $T$ dividing $BC$ in ratio $2:3$ is $\vec{T} = \frac{3\vec{B} + 2\vec{C}}{5}$? No.
If ratio $m:n$ (meaning $BT:TC = m:n$), then $\vec{T} = \frac{n \vec{B} + m \vec{C}}{m+n}$.
Here $m=2, n=3$.
So $\vec{T} = \frac{3 \vec{B} + 2 \vec{C}}{5}$.
Wait, let's check distances again.
$T = \frac{3B + 2C}{5}$.
$T - B = \frac{2(C-B)}{5}$. So $BT = \frac{2}{5} BC$.
$C - T = \frac{3(C-B)}{5}$. So $TC = \frac{3}{5} BC$.
Ratio $BT/TC = 2/3$.
Wait, $BT/TC = 2/3$ implies $T$ is closer to $B$? No, $BT$ is smaller.
But $AB=4$ and $AC=6$. The angle bisector is closer to the shorter side.
So $T$ should be closer to $B$.
$BT = 2/5 BC$. $TC = 3/5 BC$.
So $T$ is closer to $B$. Correct.
Wait, my formula $BT/TC = 2/3$ matches the theorem $AB/AC = 4/6 = 2/3$.
Wait, $AB/AC = 2/3$.
So $BT/TC = 2/3$.
But wait, $T$ divides $BC$ in ratio $2:3$. This means $BT = 2k, TC = 3k$.
Then $\vec{T} = \frac{3\vec{B} + 2\vec{C}}{5}$.
Wait, if $T$ divides $BC$ in ratio $2:3$ (from $B$), then $\vec{T} = \frac{3\vec{B} + 2\vec{C}}{5}$.
Wait, check the section formula again.
If $P$ divides $XY$ in ratio $m:n$, i.e., $XP:PY = m:n$, then $\vec{P} = \frac{n\vec{X} + m\vec{Y}}{m+n}$.
Here $B, C$ are endpoints, $T$ is the point. Ratio $BT:TC = m:n = 2:3$.
So $\vec{T} = \frac{3\vec{B} + 2\vec{C}}{2+3} = \frac{3\vec{B} + 2\vec{C}}{5}$.
Wait, if $m=2, n=3$, then $\vec{T} = \frac{3B + 2C}{5}$.
Wait, if $XP:PY = 2:3$, then $X$ (B) has weight 3, $Y$ (C) has weight 2.
So $\vec{T} = \frac{3B + 2C}{5}$.
Let's verify:
$T-B = \frac{2(C-B)}{5}$. Length is $2/5 BC$.
$C-T = \frac{3(C-B)}{5}$. Length is $3/5 BC$.
$BT/TC = (2/5)/(3/5) = 2/3$.
So this is correct.
Wait, does this match the angle bisector theorem?
$BT/TC = AB/AC$.
$AB = 4, AC = 6$. Ratio is $2:3$.
So $BT/TC = 2/3$.
So yes, the formula is correct.
Now, the angle bisector direction vector is $\vec{AT}$.
Wait, the angle bisector of angle $A$ is the ray from $A$ through $T$.
The vector $\vec{AT}$ is simply $\vec{T} - \vec{A} = \vec{T}$ (assuming origin at $A$).
Wait, no. The angle bisector of $\angle BAC$ is the ray.
Does the vector $\vec{T}$ point along the angle bisector?
Yes, because $T$ lies on the angle bisector.
So $\vec{AT}$ is the vector $\vec{T}$.
We have $\vec{T} = \frac{3\vec{B} + 2\vec{C}}{5}$.
This vector $\vec{T}$ is proportional to the angle bisector direction?
Wait, $\vec{AB} = \mathbf{b}$ and $\vec{AC} = \mathbf{c}$.
Here $|\mathbf{b}|=4, |\mathbf{c}|=6$.
So $\vec{T} = \frac{3}{5}\mathbf{b} + \frac{2}{5}\mathbf{c}$.
Wait, $\frac{\mathbf{b}}{|\mathbf{b}|} + \frac{\mathbf{c}}{|\mathbf{c}|} = \frac{\mathbf{b}}{4} + \frac{\mathbf{c}}{6}$.
$\vec{T} = \frac{3}{5}\mathbf{b} + \frac{2}{5}\mathbf{c} = \frac{1}{5} (3\mathbf{b} + 2\mathbf{c}) = \frac{3}{5}\mathbf{b} + \frac{2}{5}\mathbf{c}$.
This is not parallel to $\frac{\mathbf{b}}{4} + \frac{\mathbf{c}}{6}$.
Wait, I'm confusing the direction vector of the bisector with the vector $AT$.
The direction vector of the angle bisector is indeed proportional to $\frac{\mathbf{b}}{4} + \frac{\mathbf{c}}{6}$.
But the vector $\vec{AT}$ is the vector connecting $A$ to $T$.
Since $T$ lies on the angle bisector, $\vec{AT}$ must be parallel to the direction vector of the angle bisector.
Let's check if $\vec{T} = \frac{3}{5}\mathbf{b} + \frac{2}{5}\mathbf{c}$ is parallel to $\frac{\mathbf{b}}{4} + \frac{\mathbf{c}}{6}$.
$\frac{\mathbf{b}}{4} + \frac{\mathbf{c}}{6} = \frac{3\mathbf{b}}{12} + \frac{\mathbf{c}}{6} = \frac{3\mathbf{b} + 2\mathbf{c}}{12}$.
Wait, my derived $\vec{T}$ is $\frac{3\mathbf{b} + 2\mathbf{c}}{5}$.
Are these parallel?
$\frac{3\mathbf{b} +

# TEXT B
The problem asks for the ratio $AF/AT$ in a triangle $ABC$.
Points $D$ and $E$ lie on $AB$ and $AC$ respectively.
$T$ is on the angle bisector of $\angle A$ on the side $BC$? Or does $T$ lie on $BC$?
Let's check the notation. Usually, $T$ is the intersection of the angle bisector $\overline{AT}$ with the side $BC$.
Let's verify this from the context. The angle bisector $\overline{AT}$ intersects $\overline{BC}$ at $T$. Wait, the problem says "angle bisector $\overline{AT}$". Usually, this means $T$ is on $BC$ if $T$ is on the segment.
Looking at the diagram (although I can't see it, the text describes it).
The points $D$ and $E$ are on $AB$ and $AC$. $AD=1$, $DB=3$. So $AB = AD+DB = 1+3=4$.
$AE=2$, $EC=4$. So $AC = AE+EC = 2+4=6$.
$AT$ is the angle bisector of angle $A$. Since $T$ is usually the intersection with the opposite side, let's assume $T$ lies on $BC$. The problem states "angle bisector $\overline{AT}$ intersects $\overline{DE}$ at $F$".
Wait, usually angle bisector intersects $BC$ at some point. Let's call the intersection with $BC$ point $X$.
But the problem says "angle bisector $\overline{AT}$". This implies $T$ is a specific point on the line segment or ray $AD$? No, $T$ is a point on the bisector.
Is $T$ on $BC$? The diagram shows $T$ on the segment $BC$. Let's assume $T$ is the intersection of the angle bisector of $\angle A$ with the side $BC$.
Wait, looking at the diagram code:
`T = extension(A, incenter(A,B,C), B, C);`
This code extends the line from A through the incenter to intersect BC. So $T$ lies on $BC$.
Okay, so $T$ is the point where the angle bisector of $A$ intersects $BC$.
We are given $D$ on $AB$ with $AD=1, DB=3$, so $D$ divides $AB$ in ratio $1:3$.
$E$ on $AC$ with $AE=2, EC=4$, so $E$ divides $AC$ in ratio $2:4=1:2$.
$F$ is the intersection of $AT$ (angle bisector) and $DE$.
We need to compute $AF/AT$.

Let's set up a coordinate system or use vectors.
Or use Menelaus theorem or Van Aubel's theorem or similar mass point geometry or trigonometry.

First, let's find the ratio in which $T$ divides $BC$.
Since $AT$ is the angle bisector of $\angle BAC$, by the Angle Bisector Theorem on $\triangle ABC$, we have:
$BT / TC = AB / AC$.
We know $AB = 4$ and $AC = 6$.
So $BT / TC = 4 / 6 = 2 / 3$.
So $BT / TC = 2/3$.
Also $BC = BT + TC$.
$BT = \frac{2}{5} BC$ and $TC = \frac{3}{5} BC$.
Alternatively, let $T$ divide $BC$ in ratio $2:3$. So $\vec{BT} = \frac{2}{5} \vec{BC}$? No, $T$ is between $B$ and $C$.
$T = \frac{3B + 2C}{5}$? Let's check.
If $BT:TC = 2:3$, then $\vec{T} = \frac{3\vec{B} + 2\vec{C}}{2+3} = \frac{3\vec{B} + 2\vec{C}}{5}$. Yes.

Now consider the line segment $DE$. $D$ is on $AB$, $E$ is on $AC$.
$D$ divides $AB$ as $AD:DB = 1:3$.
$\vec{D} = \frac{3\vec{A} + 1\vec{B}}{3+1} = \frac{3\vec{A} + \vec{B}}{4}$.
Wait, $D$ is on $AB$, $AD=1, DB=3$. So $D$ is closer to $A$.
$D = \frac{1}{4}B + \frac{3}{4}A$? No, usually $D = (1-t)A + tB$.
$AD = 1, AB=4$, so $\vec{AD} = \frac{1}{4}\vec{AB}$.
So $D = A + \frac{1}{4}(B-A) = \frac{3}{4}A + \frac{1}{4}B$.
Wait, let's verify. If $D$ is close to $A$, the weight of $A$ should be larger.
The position vector $D = (1-t)A + tB$. If $D$ is close to $A$, $t$ is small.
$AD = 1$, $AB=4$. So $D = A + \frac{1}{4}(B-A)$.
$D = \frac{3}{4}A + \frac{1}{4}B$. This matches my previous check.
Let's re-evaluate.
$D$ lies on segment $AB$. $\vec{D} - \vec{A} = \frac{1}{4}(\vec{B} - \vec{A})$.
$\vec{D} = \vec{A} + \frac{1}{4}(\vec{B} - \vec{A}) = (1 - \frac{1}{4})\vec{A} + \frac{1}{4}\vec{B} = \frac{3}{4}\vec{A} + \frac{1}{4}\vec{B}$.
Wait, $AD/AB = 1/4$.
The weight formula: $D = \frac{mB + nA}{m+n}$ where $D$ divides $AB$ in ratio $n:m$? No.
If $D$ divides $AB$ in ratio $k:1$, then $D = \frac{1 \cdot A + k \cdot B}{1+k}$.
Here $AD/DB = 1/3$. So $D$ divides $AB$ in ratio $1:3$ from $A$.
So $D = \frac{3A + 1B}{1+3} = \frac{3A + B}{4}$.
Wait, if $D = \frac{3A+B}{4}$, then $D = \frac{3}{4}A + \frac{1}{4}B$.
Distance from $A$: $|D-A| = |\frac{3A+B-4A}{4}| = |\frac{B-A}{4}| = \frac{1}{4}|AB| = \frac{1}{4}AB$.
Yes, $AD = \frac{1}{4} AB = 1$. Correct.
Similarly for $E$ on $AC$: $AE/EC = 2/4 = 1/2$.
$E$ divides $AC$ in ratio $1:2$ from $A$.
$E = \frac{2A + 1C}{2+1} = \frac{2A + C}{3}$.
Wait, check ratio. $E = \frac{2}{3}A + \frac{1}{3}C$.
Distance from $A$: $|E-A| = |\frac{2A+c-3a}{3}| = |\frac{c-a}{3}| = \frac{1}{3}AC|$.
Wait, $AE = \frac{1}{3}AC$. But problem says $AE=2, EC=4$, so $AE/AC = 2/6 = 1/3$.
So yes, $E = \frac{1}{3}C + \frac{2}{3}A$.
Wait, $E = \frac{2a + 1c}{3}$. This gives coefficient of $C$ as $1/3$. So $AE = 1/3 AC$.
But problem says $AE=2, AC=6$, so $AE/AC = 1/3$. Correct.

Now $F$ is the intersection of line $AT$ and line $DE$.
$T$ is on $BC$. We established $BT/TC = 2/3$.
$T$ divides $BC$ in ratio $2:3$.
$T = \frac{3B + 2C}{5}$.

We need to find the ratio $AF/AT$.
This is a ratio of lengths along the ray from $A$.
Since $F$ lies on the segment $AT$, $F$ is a linear combination of $A$ and $T$.
But $F$ also lies on $DE$.
So $F$ is on the line passing through $D$ and $E$.
This suggests using vectors with origin $A$ as the origin.
Let's set $\vec{A} = \vec{0}$.
Then $\vec{B}$ and $\vec{C}$ are vectors from $A$.
$D$ is on $AB$, $\vec{D} = \frac{3}{4}\vec{0} + \frac{1}{4}\vec{B} = \frac{1}{4}\vec{B}$.
Wait, $D$ divides $AB$ such that $AD = 1$. So $\vec{D} = \frac{1}{4}\vec{B}$.
Actually, my previous expression for $D$ was $\frac{3A+B}{4}$ with $A=0$, so $\vec{D} = \frac{1}{4}\vec{B}$.
Similarly, $E$ is on $AC$. $\vec{E} = \frac{1}{3}\vec{C}$.
$T$ is on $BC$ such that $BT/TC = 2/3$.
Wait, $T$ lies on $BC$. We can write $\vec{T} = \frac{3\vec{B} + 2\vec{C}}{5}$.
Note that this formula assumes $T$ divides $BC$ in ratio $BT/TC = 2/3$.
Let's check.
$\vec{T} = B + t(\vec{C}-\vec{B})$.
If $\frac{BT}{TC} = \frac{2}{3}$, then $t = \frac{2}{2+3} = 2/5$.
So $\vec{T} = (1 - 2/5)\vec{B} + (2/5)\vec{C} = \frac{3}{5}\vec{B} + \frac{2}{5}\vec{C}$.
Yes, this matches $\frac{3\vec{B} + 2\vec{C}}{5}$.

Now $F$ lies on $AT$. So $\vec{F} = k \vec{T} = k \left( \frac{3}{5}\vec{B} + \frac{2}{5}\vec{C} \right)$ for some $k$.
Wait, $F$ is on the segment $AT$, so $F$ is a point on the line through $A$ (origin) and $T$.
Since $A$ is origin, $\vec{F} = s \cdot \vec{T} = s \cdot \frac{1}{5}(3\vec{B} + 2\vec{C})$.
Wait, no. $F$ lies on the ray $AT$. So $\vec{F}$ is a scalar multiple of $\vec{T}. Let's say $\vec{F} = \lambda \vec{T}$.
Since $T$ is on the ray from $A$, and $F$ is on the segment $AT$?
The problem asks for $AF/AT$. So we need to find $\lambda$ such that $\vec{F} = \lambda \vec{T}$.
Then $AF = |\lambda \vec{T}| = |\lambda| AT$. So $AF/AT = |\lambda|$.
But $F$ lies on the line segment $AT$ (from the diagram description). So $\lambda \in [0, 1]$.
We need to find $\lambda$ such that $F$ lies on the line $DE$.

$D$ is on $AB$, $\vec{D} = \frac{1}{4}\vec{B}$.
$E$ is on $AC$, $\vec{E} = \frac{1}{3}\vec{C}$.
The line $DE$ consists of points $X$ such that $\vec{X} = \mu \vec{D} + (1-\mu)\vec{E}$?
No, points on the line through $D$ and $E$.
Since $D$ and $E$ are fixed points, any point on the line $DE$ can be written as $u\vec{D} + v\vec{E}$ with $u+v=1$.
Or, more conveniently using the fact that $D$ and $E$ are on axes:
$\vec{D} = \frac{1}{4}\vec{B}$, $\vec{E} = \frac{1}{3}\vec{C}$.
Wait, this is not general enough.
The line $DE$ equation in terms of barycentric coordinates or affine combination:
$\vec{X}$ is on $DE$ if it can be written as $\vec{X} = (1-t)\vec{D} + t\vec{E}$ for some $t$.
Or we can say that $D, E, F$ are collinear? No, $D, E, F$ are collinear.
Wait, $F$ lies on $DE$. So $\vec{F}$ is a linear combination of $\vec{D}$ and $\vec{E}$.
$\vec{F} = \alpha \vec{D} + \beta \vec{E}$ with $\alpha + \beta = 1$.
We know $\vec{D} = \frac{1}{4}\vec{B}$ and $\vec{E} = \frac{1}{3}\vec{C}$.
So $\vec{F} = \alpha (\frac{1}{4}\vec{B}) + \beta (\frac{1}{3}\vec{C})$.
So $\vec{F} = \frac{\alpha}{4}\vec{B} + \frac{\beta}{3}\vec{C}$.

But we also know that $\vec{F}$ is on the line $AT$.
Line $AT$ connects $A$ (origin) and $T$.
$\vec{T} = \frac{3}{5}\vec{B} + \frac{2}{5}\vec{C}$.
Since $F$ is on the ray $AT$, $\vec{F}$ must be a scalar multiple of $\vec{T}$.
Let $\vec{F} = \gamma \vec{T} = \gamma \frac{3}{5}\vec{B} + \gamma \frac{2}{5}\vec{C}$.
So we have two expressions for $\vec{F}$:
1) $\vec{F} = \frac{\alpha}{4}\vec{B} + \frac{\beta}{3}\vec{C}$
2) $\vec{F} = \frac{3\gamma}{5}\vec{B} + \frac{2\gamma}{5}\vec{C}$

We need to find $\gamma$ (which is the ratio $AF/AT$) such that both expressions represent the same vector.
Since $\vec{B}$ and $\vec{C}$ are linearly independent (as $B, C$ are distinct vertices of a triangle), the coefficients of $\vec{B}$ and $\vec{C}$ must be equal in both expressions.

Comparing coefficients of $\vec{B}$:
$\frac{\alpha}{4} = \frac{3\gamma}{5}$

Comparing coefficients of $\vec{C}$:
$\frac{\beta}{3} = \frac{2\gamma}{5}$

We also have the constraint that $F$ lies on the line segment $DE$, so $\alpha + \beta = 1$ is not strictly required if we just say $F$ is on the line, but if $F$ is on the segment, we need $\alpha + \beta = 1$. However, we can just find $\gamma$.
Actually, $F$ lies on the line $DE$. So $\vec{F}$ is a linear combination of $\vec{D}$ and $\vec{E}$ summing to 1. So $\alpha + \beta = 1$.
Let's check if this is needed or consistent.
From the equations:
1) $\alpha = \frac{12\gamma}{5}$
2) $\beta = \frac{6\gamma}{5}$
Then $\alpha + \beta = \frac{18\gamma}{5}$.
This does not equal 1 in general. This suggests that my assumption about $\alpha + \beta = 1$ is correct for $F$ being on the line $DE$.
Wait, for points on a line, the sum of coefficients is not necessarily 1 unless we are expressing in terms of basis vectors that sum to the position vector? No.
Let's clarify.
Any point on the line through $D$ and $E$ can be written as $\vec{X} = (1-t)\vec{D} + t\vec{E}$ for some real $t$.
In this case, coefficients sum to $(1-t) + t = 1$.
So yes, $\alpha + \beta = 1$ should hold.
So we have a system of three equations with three unknowns $\alpha, \beta, \gamma$:
$\alpha = \frac{12\gamma}{5}$
$\beta = \frac{6\gamma}{5}$
$\alpha + \beta = 1$

Substituting $\alpha$ and $\beta$:
$\frac{12\gamma}{5} + \frac{6\gamma}{5} = 1$
$\frac{18\gamma}{5} = 1$
$\gamma = \frac{5}{18}$

This $\gamma$ is the scalar such that $\vec{F} = \gamma \vec{T}$.
So $F$ is $\gamma$ times the vector $\vec{T}$ (assuming $A$ is origin).
Thus $AF = \gamma \cdot AT$.
So $\frac{AF}{AT} = \gamma = \frac{5}{18}$.

Wait, I should double check the calculations.
Let's re-derive using Menelaus theorem or Mass Point Geometry.

**Method 1: Mass Point Geometry**
Assign masses to vertices $A, B, C$ such that $D$ is the center of mass of $A$ and $B$, and $E$ is the center of mass of $A$ and $C$.
Wait, $D$ lies on $AB$. $D$ divides $AB$ in ratio $1:3$.
For $D$ to be the center of mass, $m_A \cdot AD = m_B \cdot DB$? No, mass is inversely proportional to distance from the center.
So $m_A \cdot 1 = m_B \cdot 3$ (since distance from center is proportional to inverse mass? No).
The lever rule: $m_A \cdot AD = m_B \cdot DB$ is wrong. It's $m_A \cdot AD = m_B \cdot DB$ if $D$ is the fulcrum?
Let's recall: Center of mass of $A$ (mass $m_A$) and $B$ (mass $m_B$) lies on $AB$ at distance $d_B$ from $B$ such that $m_B \cdot d_B = m_A \cdot d_A$.
Here, $D$ is the point on $AB$. $AD:DB = 1:3$.
So $m_A \cdot 1 = m_B \cdot 3$? No.
Usually, if $D$ divides $AB$ in ratio $1:3$ (from A), then we assign masses $m_A, m_B$ such that $D$ is their balance point.
The distance from $D$ to $A$ is 1 unit, to $B$ is 3 units.
For balance: $m_A \times (\text{dist } D \text{ to } A) = m_B \times (\text{dist } D \text{ to } B)$.
So $m_A \times 1 = m_B \times 3$.
Thus, assign $m_A = 3$ and $m_B = 1$.
Then the center of mass of $A$ and $B$ is $D$ with mass $m_A+m_B = 4$.

Now consider point $E$ on $AC$. $AE:EC = 2:4 = 1:2$.
Using the same logic for $E$ (balance of $A$ and $C$):
$m_A \times AE = m_C \times EC$.
$2 \times m_A$? No, distance $AE$ is proportional to mass at $C$.
Wait, $D$ is the balance point for $A$ and $B$. Here we have masses $3$ and $1$.
$E$ is the balance point for $A$ and $C$ with ratio $1:2$.
So $m_A \times 2 = m_C \times 4$? Wait, let's use the ratio of segments.
$AE/AC = 1/3$. So $E$ divides $AC$ as $1:2$.
Condition for balance: $m_A \cdot AE = m_C \cdot EC$. No, that's not right.
The formula is $m_A \cdot AE = m_C \cdot EC$? No.
The balance condition: $m_A \cdot d(A,E) = m_C \cdot d(C,E)$ is incorrect.
Correct condition: The mass at $A$ times distance to balance point equals mass at $C$ times distance from $C$ to balance point.
So $m_A \cdot AE = m_C \cdot EC$.
Given $AE/EC = 1/2$, we have $AE = 1$ unit, $EC = 2$ units.
So $m_A \cdot 1 = m_C \cdot 2$? No, $m_A$ is at $A$, $m_C$ is at $C$.
Distance from balance point to $A$ is proportional to inverse of $m_A$.
Distance from balance point to $C$ is proportional to inverse of $m_C$.
So $\frac{m_A}{m_C} = \frac{EC}{AE} = \frac{2}{1} = 2$.
So $m_A = 2$ and $m_C = 1$?
Wait, check: $2 \cdot AE = 1 \cdot EC \Rightarrow 2 \cdot 1 = 1 \cdot 2$. Correct.
But we already set $m_A = 3$ for the first condition.
Conflict!
So we need a common $m_A$.
From $D$: $m_A/m_B = 3/1$ (since $AD/DB=1/3$). Wait, check ratio again.
$AD=1, DB=3$. $AD/DB = 1/3$.
Balance condition: $m_A \cdot AD = m_B \cdot DB$ is wrong. It is $m_A \cdot AD = m_B \cdot DB$ if $D$ is between $A$ and $B$.
No. Center of mass $D$ satisfies $m_A \vec{A} + m_B \vec{B} = (m_A+m_B)\vec{D}$.
$\vec{D} - \vec{A} = \frac{m_B}{m_A+m_B} (\vec{B}-\vec{A})$.
So the ratio $\frac{AD}{DB} = \frac{m_B}{m_A}$.
Wait, vector algebra: $\vec{D} = \frac{m_A \vec{A} + m_B \vec{B}}{m_A+m_B}$.
Then $\vec{D} - \vec{A} = \frac{m_B}{m_A+m_B}(\vec{B}-\vec{A})$.
So $\frac{AD}{AB} = \frac{m_B}{m_A+m_B} = \frac{1}{1+3} = 1/4$.
So $AD/DB = 1/3$.
This implies $m_A$ corresponds to the weight of the segment from $D$ to $B$, and $m_B$ to $A$? No.
The ratio of distances is inversely proportional to the masses.
$AD/DB = m_B/m_A$.
So $1/3 = m_B/m_A \implies m_A = 3 m_B$.
Let $m_B = 1$, then $m_A = 3$.

Now for point $E$ on $AC$. $AE/EC = 1/2$.
Similarly, $AE/EC = m_C/m_A$.
So $1/2 = m_C/m_A \implies m_A = 2 m_C$.
Now we have $m_A$ must be equal in both cases.
In first case, $m_A = 3 m_B$.
In second case, $m_A = 2 m_C$.
To make $m_A$ the same, we need a common multiple.
However, mass point geometry requires a single system of masses for the triangle.
But $F$ is the intersection of cevians? No, $F$ is intersection of a cevian $AT$ with chord $DE$.
This is not a standard cevian concurrency situation directly.
However, we can extend this.
We have a system of masses $m_A, m_B, m_C$.
$D$ is on $AB$ such that $m_A$ and $m_B$ balance at $D$.
$E$ is on $AC$ such that $m_A$ and $m_C$ balance at $E$.
For this to be consistent, the mass at $A$ must be the same.
We have $m_A \cdot AD = m_B \cdot DB$? No, $m_A/m_B = DB/AD = 3/1$.
We have $m_A/m_C = EC/AE = 4/2 = 2/1$.
So let $m_B = 1$. Then $m_A = 3$.
Then from second relation, $3/1 = 2 \implies m_C = 3/2$.
So we can choose masses: $m_A = 3, m_B = 1, m_C = 1.5$.
To avoid fractions, multiply all by 2: $m_A = 6, m_B = 2, m_C = 3$.
Check ratios:
On $AB$: $m_A/m_B = 6/2 = 3 = DB/AD = 3/1$. Correct.
On $AC$: $m_A/m_C = 6/3 = 2 = EC/AE = 4/2$. Correct.
Now, what does this tell us about the cevian $AT$?
Wait, $AT$ is the angle bisector of $A$.
The angle bisector is not necessarily a cevian defined by masses.
However, $T$ is the point where the angle bisector meets $BC$.
In the mass point system, the point on $BC$ that balances masses $m_B$ and $m_C$ is $T'$.
The ratio $BT'/T'C = m_C/m_B = 3/2$.
We established earlier that for the angle bisector $AT$, $BT/TC = 2/3$.
Wait, we have $BT/TC = 2/3$, so $BT/TC = 2/3$.
From masses: $BT'/T'C = 3/2$.
This is the reciprocal!
Wait, Angle Bisector Theorem says $BT/TC = AB/AC = 4/6 = 2/3$.
So the point $T$ lies on $BC$ such that $BT/TC = 2/3$.
But the masses give us $BT'/T'C = 3/2$.
So $T$ is not the point balancing $m_B$ and $m_C$ with these masses.
Wait, $T$ is defined by $BT/TC = 2/3$.
This means $T$ divides $BC$ in ratio $2:3$.
The mass point method assigns masses such that the center of mass of $B$ and $C$ is at $T$.
This would imply $m_B \cdot 3 = m_C \cdot 2$? No, $m_B/BC\_ratio = m_C/TC\_ratio$.
For center of mass on $BC$, $T$ divides $BC$ in $m_C : m_B$.
So $BT/TC = m_C/m_B$.
We have $BT/TC = 2/3$. So $m_C/m_B = 2/3$.
This gives us a constraint on $m_B, m_C$.
But we also have constraints from $D$ and $E$ on $AB$ and $AC$.
    On $AB$: $AD/DB = 1/3$, so $m_B/m_A = 1/3 \implies m_A = 3m_B$.
    On $AC$: $AE/EC = 1/2$, so $m_C/m_A = 1/2 \implies m_A = 2m_C$.
Wait, if $D$ is balance point of $A,B$, then $AD/DB = m_B/m_A = 3/1$.
Wait, $AD=1, DB=3$. $AD/DB=1/3$. So $m_B/m_A = 1/3 \implies m_A = 3m_B$.
If $E$ is balance point of $A,C$, then $AE/EC = 2/4 = 1/2$.
So $m_C/m_A = 1/2 \implies m_A = 2m_C$.
So we have $m_A = 3m_B$ and $m_A = 2m_C$.
This implies $m_B = \frac{1}{3} m_A$ and $m_C = \frac{1}{2} m_A$.
Let $m_A = 6$. Then $m_B = 2, m_C = 3$.
Now, what is the ratio $BT/TC$ determined by these masses?
It is $m_C/m_B = 3/2$.
But we know from Angle Bisector Theorem that $BT/TC = 2/3$.
So there is a contradiction here. $m_C/m_B$ determines the ratio $BT/TC$ on the cevian.
Wait, for $T$ to be the intersection of $AT$ and $BC$, and $AT$ is the angle bisector, the ratio is $2/3$.
But for $T$ to be the center of mass of $B$ and $C$ with masses $m_B$ and $m_C$, the ratio is $m_C/m_B$.
So we have a contradiction if we assume the mass system comes from $A,B,C$ balancing at $D,E$ and $T$.
This means $T$ (angle bisector intersection) is NOT the same point as the center of mass of $B$ and $C$ given those masses.
Wait, mass point geometry is a tool to solve for ratios when cevians intersect at a common point. Here we have a specific geometric setup where $AT$ is a special line (angle bisector).
Mass point geometry is not directly applicable to find the ratio on $AT$ unless we construct a system where $T$ is the center of mass of $B$ and $C$.
But we found that to get $D$ and $E$ correctly, we need $m_A=6, m_B=2, m_C=3$.
With these masses, the center of mass on $BC$ (let's call it $T'$) would divide $BC$ in $3/2$.
But the actual intersection $T$ divides $BC$ in $2/3$.
These are different points.
So we cannot use this mass system to directly find the ratio along $AT$ using just the masses $m_A, m_B, m_C$.
However, we can assign *different* masses to the system to make $T$ a balance point.
To make $T$ a balance point of $B$ and $C$, we need
