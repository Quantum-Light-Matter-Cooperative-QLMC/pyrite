# Selection of joint photon fields

The [Born screen](kinematic-validity-envelope.md) compares the diffracted
amplitude with the drive and the extinction length with the available path.
A reflection can mix substantially only if coupling is appreciable and the
wave can propagate long enough. Campaign lowering uses the existing conservative
thresholds $D\ge 0.01$ and $R\le 1$ on the same reflection. Zero coupling
or vanishing thickness leaves the requested model unchanged.

The independent review for #2058 traced the single-reflection path through
case validation to the [joint field](dtr-transported-current.md). For
multiple reflections the same Born trigger is followed by the
[photon isolation screen](photon-reflection-isolation.md), using all
selected rows instead of only the ones that trip the Born trigger. An
explicit two-beam request skips the Born trigger and uses the same isolation
gate. Unsupported geometries retain the existing validation and
central-ray warning. If isolation fails or is unknown, the whole case uses
kinematic lines and the requested planar TR mode. Explicit two-beam requests
fall back to history TR. Planar TR still requires mean dielectric data on
the scored band. An admitted explicit case retains its lattice
origin. Bunch TR selection is preserved.

The case records pair separations and the selected model. Live and replay
paths share the scoring route, including a check on any rescored energy
and ray coordinates. The Born trigger still represents the central incident
ray. The transport-only legacy bypass skips automatic selection.
