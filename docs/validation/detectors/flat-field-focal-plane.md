# `flat-field-focal-plane` — independent verification

The claim covers `FlatFieldMount`, `Grating.from_catalog` and `Grating.mount_residuals` in `detectors/grating.py`. The source is plane–line intersection in the dispersion plane, using the flat-field geometry of Kita, Harada, Nakano & Kuroda, *Appl. Opt.* 22, 512 (1983).

## 1. Scope

- Module convention: angles from the grating normal, $\sin\beta=m\lambda/d-\sin\alpha$, so $m=0$ gives $\beta=-\alpha$.
- `FlatFieldMount(entrance_arm_mm, focal_distance_mm, focal_normal_rad, focal_plane_length_mm=None, band_nm=None, band_beta_rad=None)`: `focal_distance_mm` is $r_H'$ [mm], `focal_normal_rad` is $\beta_H$ [rad], a directed angle in $(-\pi,\pi)$. The principal diffraction ray has $|\beta|\le\pi/2$.
- `position_mm(beta_rad)` returns $s$ [mm]; `exit_arm_mm(beta_rad)` returns $r'$ [mm].
- `Grating.from_catalog(name)` lowers a `[gratings.NAME]` record. The schema gives `"sum"` as $m\lambda=d(\sin\alpha+\sin\beta)$ and `"difference"` as $m\lambda=d(\sin\alpha-\sin\beta)$, with `band_nm` in nm and `beta_deg`, `beta_H_deg` in degrees.
- `mount_residuals()` returns the computed-minus-tabulated band-end $\beta$ in degrees, the fractional exit-arm errors $r'/r'_{\rm tab}-1$, and $\lvert s(\beta_{\rm long})-s(\beta_{\rm short})\rvert/L_{\rm tab}-1$.
- `_focal_plane` returns $(s, ds/d\beta)$ for the flux Jacobian.
- Assumptions: point source at the grating centre, rays in the dispersion plane, no defocus, coma or VLS aberration.

## 2. Independent derivation (before reading the implementation bodies)

### Plane–line intersection

Put the grating centre at the origin of the dispersion plane, with the grating normal along $\hat{\mathbf y}$ and angles measured from it toward $+\hat{\mathbf x}$. A ray at angle $\beta$ has direction

$$
\hat{\mathbf u}(\beta)=(\sin\beta,\ \cos\beta).
$$

The focal plane is $\{\mathbf p:\mathbf p\cdot\hat{\mathbf n}_H=r_H'\}$ with $\hat{\mathbf n}_H=\hat{\mathbf u}(\beta_H)$. The ray $\mathbf p=t\,\hat{\mathbf u}(\beta)$ meets it where $t\,\hat{\mathbf u}(\beta)\cdot\hat{\mathbf u}(\beta_H)=t\cos(\beta-\beta_H)=r_H'$, so the exit arm is

$$
r'(\beta)=\frac{r_H'}{\cos(\beta-\beta_H)},\qquad \lvert\beta-\beta_H\rvert<\tfrac{\pi}{2}.
$$

Choose the in-plane unit tangent as the direction of increasing $\beta$, $\hat{\mathbf e}=d\hat{\mathbf u}/d\beta\rvert_{\beta_H}=(\cos\beta_H,\,-\sin\beta_H)$. The foot of the perpendicular is $r_H'\hat{\mathbf n}_H$, and $\hat{\mathbf n}_H\cdot\hat{\mathbf e}=0$, so the offset from the foot is

$$
s(\beta)=r'(\beta)\,\hat{\mathbf u}(\beta)\cdot\hat{\mathbf e}
=\frac{r_H'\,(\sin\beta\cos\beta_H-\cos\beta\sin\beta_H)}{\cos(\beta-\beta_H)}
=\boxed{r_H'\tan(\beta-\beta_H)}.
$$

Handedness: $s$ increases with $\beta$. At $\beta=\beta_H$, $s=0$ (the foot). The map is the explicit-distance flat-detector map $L\tan(\beta-\beta_{\rm ref})$ with $L=r_H'$ and $\beta_{\rm ref}=\beta_H$.

### Slope

$$
\frac{ds}{d\beta}=\frac{r_H'}{\cos^2(\beta-\beta_H)}=\frac{r'(\beta)^2}{r_H'}>0 .
$$

Chained with the grating equation, $d\beta/d\lambda=m/(d\cos\beta)$.

### Plane perpendicular to the grating surface

$\tan$ has period $\pi$, so $\tan(\beta\mp\tfrac{\pi}{2})=-\cot\beta$ for **both** signs:

$$
\lim_{\beta_H\to+90°}s=\lim_{\beta_H\to-90°}s=-r_H'\cot\beta .
$$

At $\beta_H=+90°$ the plane is $x=r_H'$ and $\hat{\mathbf e}=(0,-1)$. The ray reaches height $y=r_H'\cot\beta$ above the grating plane, and $s=-y$. At $\beta_H=-90°$ the plane is $x=-r_H'$, $\hat{\mathbf e}=(0,+1)$ and $y=-r_H'\cot\beta$ (positive for $\beta<0$), so $s=+y=-r_H'\cot\beta$. In both cases the foot lies in the grating surface plane, so $s$ is the signed distance from that plane. The unsigned height is $\pm r_H'\cot\beta$. The original verification caught a sign error in the negative-normal limit in the claim text. Both signs now have regression tests.

### Order-convention mapping

A `"difference"` record has $\sin\beta_D=\sin\alpha-m\lambda/d$. The module solves $\sin\beta_S=m\lambda/d-\sin\alpha=-\sin\beta_D$, so $\beta_S=-\beta_D$ with the same $m$ and the same $\alpha$. The `"difference"` frame is the module frame reflected about the grating normal ($x\to-x$). Every angle measured from the normal therefore changes sign, including $\beta_H$ and the tabulated band-end $\beta$, while $r$, $r_H'$, $r'$ and lengths are unchanged. Under the reflection $s_S(\beta_S)=r_H'\tan(-\beta_D+\beta_{H,D})=-s_D(\beta_D)$, so $s$ changes sign and the focal-plane length $\lvert\Delta s\rvert$ is unchanged.

### Residuals

$E\,[{\rm eV}]=hc/\lambda=12398.4198\,{\rm eV\,\mathring{A}}/(10\,\lambda[{\rm nm}])$. Then $\beta=\arcsin(m\lambda/d-\sin\alpha)$ at both band ends, the angle residual is $\beta_{\rm calc}-\beta_{\rm tab}$, and the length residual is $\lvert s(\beta_2)-s(\beta_1)\rvert/L_{\rm tab}-1$.

## 3. Forward intersections

The signed distance is positive. Reversing the normal alone changes the plane.
In particular, a normal past grazing can describe a perfectly reachable plane
whose perpendicular foot lies behind the grating surface. For a normal at
$120°$, a ray at $60°$ reaches the plane after $2r_H'$ with offset
$-\sqrt{3}r_H'$. Reflecting both angles reverses only the offset.

`FlatFieldMount._forward_cosine` tests the dot product before accepting the
intersection. A zero dot product means the ray runs parallel to the plane.
A negative value puts the intersection behind the ray origin. The code treats
positive projections within four binary64 machine epsilons of zero as parallel
to cover angular conversion and subtraction roundoff. Position, exit arm and
the slope used for the slit image all return NaN for these misses and for rays
outside the principal range. This guard applies only to the mount.

## 4. Independent checks

- Solving the two-component system $[\hat{\mathbf u},-\hat{\mathbf e}](r',s)^T=r_H'\hat{\mathbf n}_H$ independently agreed with the original forward map to relative error $6\times10^{-15}$ on 2,000 random synthetic rays. A central difference checked the slope to $9\times10^{-11}$.
- A second derivation checked both sides of grazing. For every whole-degree normal from $-179°$ to $179°$ and ray from $-89°$ to $89°$, the determinant calculation classified 32,041 forward intersections, 358 parallel rays and 31,862 rearward intersections. The largest absolute dot product at parallel contact was $3.34\times10^{-16}$. Forward discrepancies from the analytic formulas were at most $1.16\times10^{-14}$, scaling path error by $r'$ and offset error by $\max(r_H',|s|)$.
- The synthetic catalog tests exercise both order conventions, including normals at and past grazing. The band-end angles, exit arms and focal span provide independent checks of orientation and dimensions. Distances are in mm, derivatives in mm per radian, and the angle residuals in degrees.

The independent derivations agree with the implementation. The tests listed in the [ledger](../ledger-grazing-grating-spectrometer.md#flat-field-focal-plane) anchor the claim.
