# Building a Physical Double Pendulum for ChaosCam

This guide specifies two verified hardware builds for tracking planar double-pendulum dynamics with **ChaosCam**:

- **Design A (Low-Cost Classroom / DIY Build, ~$10–25)**: Rulers or aluminum flat bar, bolts, washers, and basic skate bearings. Ideal for Experiments A–E and classroom demos.
- **Design B (Higher-Precision Laboratory Build, ~$60–150)**: CNC/hand-machined rigid aluminum or carbon-fiber links, degreased low-friction ball bearings, counterbored joint spacers, and experimentally measured center-of-mass (`r_i`) and moment of inertia (`I_i`). Recommended for parameter identification (Experiment H), energy-budget checks (Experiment B), and long low-damping runs (Experiment F).

> **Critical Physics Note — Rigid Arms Are NOT Massless Point Masses**
>
> Real hardware built from rulers, wood, steel, or aluminum strips has **distributed mass** along every arm. It **cannot** be accurately modeled by placing point masses `m1, m2` at the joint centers `L1, L2` with `I1 = I2 = 0`.
>
> For a single uniform rigid rod of length `L` pivoted at one end:
> - Center of mass lies at `r = L / 2` (not `L`).
> - Rotational inertia about the center of mass is `I_com = (1/12) m L^2` (not `0`).
> - By the parallel-axis theorem, `I_pivot = I_com + m r^2 = (1/3) m L^2`.
> - Its **effective simple-pendulum length** is `L_eff = I_pivot / (m r) = (2/3) L`.
>
> Because period scales as `sqrt(L_eff / g)`, a naive point-mass model placed at `L` predicts a swing period that is `sqrt(3/2) ≈ 22.5%` too **slow** on a single rod alone. In a coupled double pendulum, that frequency mismatch compounds nonlinearly and causes open-loop forecasts to drift completely out of phase within 1–2 swings. Always select `ModelType.RIGID_BODY` in ChaosCam and enter (or measure) `r1, r2, I1, I2` for physical hardware.

---

## Coordinate & Parameter Naming

All physical measurements entered into ChaosCam must be in **SI units**:

| Symbol | Quantity | SI Unit | Physical Definition |
|---|---|---|---|
| `L1` | Upper arm length | `m` | Exact center-to-center distance from pivot **P0** axis to middle joint **P1** axis |
| `L2` | Lower arm length | `m` | Exact center-to-center distance from middle joint **P1** axis to distal marker **P2** center |
| `m1`, `m2` | Link masses | `kg` | Mass of each moving link assembly (excluding stationary base bearing/mount) |
| `r1`, `r2` | COM offsets | `m` | Distance from each link's **proximal pivot axis** to that link's center of mass |
| `I1`, `I2` | Moments of inertia | `kg·m^2` | Rotational inertia of each link **about its own center of mass** (not about its pivot) |

---

## Design A — Low-Cost DIY Build (~$10–25)

### Bill of Materials
- **Upper & lower arms**: Two rigid 30 cm plastic/wooden/aluminum rulers, or 25 mm × 3 mm aluminum flat bar cut to ~25 cm each (`L1 ≈ 0.25 m`, `L2 ≈ 0.25 m`). Avoid thin flexible plastic that bends during fast reversals.
- **Bearings / low-friction pivots**: Two 608-2RS or 608ZZ skateboard bearings (8 mm bore × 22 mm OD × 7 mm width). Optionally pry off one dust shield and flush grease with isopropyl alcohol for lower viscous drag (leave dry or apply one drop of light sewing-machine/watch oil).
- **Hardware**:
  - 2× M8 bolts (40–50 mm long) or 5/16" shoulder bolts
  - 4× M8 nylon locknuts (or jam nuts)
  - 6–8× thin M8 steel flat washers (act as clearance spacers so arms never rub)
  - Optional: 50–100 g hex nuts/washers bolted near the tip of the lower arm if you want a slightly higher ratio of tip mass to arm mass
- **Wall / Bench Mount**: Heavy wooden L-bracket, C-clamp to a sturdy desk edge, or bolted stand cantilevered ~5 cm clear of the wall so the arms never strike the backdrop.
- **Markers**: Print `printable/markers_sheet.pdf` at **100% / Actual Size** on matte cardstock (`P0` Blue, `P1` Green, `P2` Red).

### Assembly Steps
1. **Drill Pivot Holes**:
   - Mark hole centers precisely `L1 = 0.250 m` apart on Arm 1 (`P0` and `P1`) and `L2 = 0.250 m` apart on Arm 2 (`P1` and `P2` marker hole).
   - Start with a 2 mm pilot hole, then step up carefully to fit your bearing outer diameter (press-fit or secured with epoxy/superglue) or M8 bolt clearance. Keep holes strictly collinear along the link midline.
2. **Mount Upper Pivot (P0)**:
   - Bolt Bearing 1 securely to the rigid cantilevered bracket with enough clearance (at least `3–4 cm`) from any wall or upright post.
   - Verify the bolt axis is **horizontal** using a bubble level so the pendulum swings strictly in a vertical plane.
3. **Assemble Lower Joint (P1) Without Rubbing**:
   - Sandwich Bearing 2 between Arm 1 and Arm 2 using thin flat washers contacting **only the inner race** of the bearing.
   - Tighten locknuts firmly enough to eliminate axial wobble (out-of-plane flop!), yet verify Arm 2 spins freely with your finger for at least **20–40 seconds** after a gentle flick.
4. **Attach Color Tracking Markers**:
   - Trim **P0 (Blue)**, **P1 (Green)**, and **P2 (Red)** along the dashed rings.
   - Stick them on flat matte discs centered exactly over each axis using the printed white crosshairs:
     - **P0 (Blue)** on the **stationary** pivot cap/frame — it must not rotate asymmetrically or wobble off-center.
     - **P1 (Green)** centered on the rotating **middle joint** axle.
     - **P2 (Red)** centered at the exact measured distance `L2` from `P1` (the physical center of the tip marker defines `L2`).
   - Use **20 mm** or **25 mm** matte discs for typical webcam framing (`1280×720` at `1.2–1.8 m` distance).

### Expected Performance (Design A)
- Typical viscous damping decay: 10–30 s of visible motion from high energy.
- Arm-length calibration CV: typically `0.5–2.0%`.
- Well suited for Experiments A (normal modes), B (qualitative energy decay), C (point-mass vs rigid-body comparison), and D (qualitative sensitivity to release).

---

## Design B — Higher-Precision Laboratory Build (~$60–150)

### Bill of Materials
- **Rigid arms**: 6061-T6 aluminum flat bar (`25 mm × 6 mm`) or woven carbon-fiber plate (`3–4 mm` thick), CNC/mill drilled so bearing bores are strictly perpendicular to the arm faces (`< 0.1°` tilt eliminates out-of-plane wobble).
- **Precision bearings**: Hybrid ceramic Si3N4 or ABEC-7/ABEC-9 full-steel 608 bearings, ultrasonically degreased in acetone/IPA and run completely dry (or lubricated with ultra-light synthetic instrument oil).
- **Stepped spacers & hardened ground shafts**: Precision 8 mm ground dowel pins or stepped shoulder bolts so clamping load passes strictly through inner bearing races without binding.
- **Rigid frame**: 2020/3030 aluminum T-slot extrusion frame anchored with gusset brackets and weighted/clamped to the benchtop to eliminate recoil vibration.
- **Optional electromechanical release latch**: Solenoid pin or fine cotton thread burned/cut at a repeatable wooden/aluminum release stop for Experiment D repeatability tests.
- **High-speed camera**: USB3 global-shutter camera or smartphone recorded at **120–240 fps** with manual shutter speed `<= 1/500 s` (eliminates rolling-shutter skew and motion blur!).

### Recommended Geometry
- `L1 = 0.200–0.250 m`, `L2 = 0.200–0.250 m` (stays compact inside a 16:9 frame with generous sweep margin).
- Stagger Arm 2 roughly `12–18 mm` in front of Arm 1 along the Z axis, keeping the offset as small as safely possible (`< 20 mm`) to minimize parallax error between the P1/P2 plane and P0 plane.
- Paint metallic arms **matte dark gray or black** (or match the backdrop) so reflections do not confuse HSV color segmentation.

---

## Measuring Real Rigid-Body Parameters (`m_i, L_i, r_i, I_i`)

For **Design B** (and highly recommended for **Design A**), measure each arm **independently before final assembly**:

1. **Mass (`m1`, `m2`)**: Weigh each completed link (arm + its rigidly attached marker/tip weights; carefully account for which side of the bearing belongs to each link) on a digital scale (`0.1 g` precision or better). Convert grams to `kg`.
2. **Pivot-to-Joint Length (`L1`, `L2`)**: Measure center-to-center distance between axis pins using digital calipers or a rigid steel rule (`0.5 mm` accuracy or better). Convert to `m`.
3. **Center of Mass Offset (`r1`, `r2`)**:
   - Balance the isolated arm horizontally across a sharp knife edge (e.g., triangular prism or metal ruler edge) until it balances level.
   - Mark the balance line; measure the distance from the arm's **proximal pivot center** to the balance line. That distance is `r_i` (in meters).
4. **Moment of Inertia About COM (`I1`, `I2`)** *(Compound-Pendulum Period Method)*:
   - Hang the isolated arm from its proximal pivot pin on a low-friction bearing.
   - Release from a small angle (`< 10° / 0.17 rad`) and time **20 complete oscillations** (use high-fps video for `< 0.5%` accuracy) to obtain period `T_0 = t_20 / 20`.
   - Compute pivot inertia:
     $$I_{\text{pivot}} = m \, g \, r \left(\frac{T_0}{2\pi}\right)^2$$
   - Subtract the parallel-axis term to get **COM inertia** (what ChaosCam expects in `PendulumParameters.I1 / I2`):
     $$I_{\text{com}} = I_{\text{pivot}} - m \, r^2$$
   - Sanity check: if the arm is a nearly uniform rod with no extra end masses, expect `r ≈ L/2` and `I_com ≈ (1/12) m L^2`. If `I_com` comes out negative or far from expected, double-check `r`, `L`, `T_0`, and verify there was no pivot rubbing.

---

## Backdrop, Lighting & Camera Placement

1. **Backdrop**: Use a matte white, light gray, or matte black poster board / foam sheet positioned `10–20 cm` behind the swing plane. Ensure no blue, green, or red objects appear inside the field of view.
2. **Lighting**: Two diffuse flicker-free LED panels placed left and right at ~`45°` prevent specular glare on markers and cast minimal moving shadows onto the backdrop. Avoid cheap AC-powered bulbs or PWM-dimmed LEDs that flicker at 100/120 Hz.
3. **Camera Alignment**:
   - Place the lens **square (perpendicular)** to the vertical swing plane and level with the center of the full reachable circle (`~15–20 cm` below `P0`).
   - Lock **manual focus**, **manual exposure**, and **manual white balance** (auto-exposure shifts HSV hue/saturation during fast motion!).
   - Mount on a rigid tripod completely decoupled from the pendulum frame — bench vibrations transfer directly to camera pixels.
   - Prefer **constant frame rate (CFR)** video recording (avoid variable-frame-rate phone defaults if possible; ChaosCam checks VFR jitter diagnostics).

---

## Safety Checklist

- Keep clear of the full circular sweep radius `L1 + L2` plus `10 cm` margin during high-energy swings.
- Double-check locknut/bearing retention before every release — flying bolts or unsecured tip weights are dangerous at high angular velocity (`omega > 15 rad/s`).
- Clamp benchtop stands firmly so recoil torque from rapid flips cannot walk the rig off the table edge.
- Never allow fingers or hair near the middle joint pinch gap during motion.
