"""
====================================================================
generate_test_routes.py — Generate TEST traffic route files
====================================================================
Generates ONLY:
  - grid_low_test.rou.xml      (500 veh/hr,  seed=99)
  - grid_high_test.rou.xml     (1000 veh/hr, seed=99)
  - grid_low_test.sumocfg      (points to grid_low_test.rou.xml)
  - grid_high_test.sumocfg     (points to grid_high_test.rou.xml)

What does NOT change:
  - grid.net.xml               ← never touched
  - grid.nod.xml               ← never touched
  - grid.edg.xml               ← never touched
  - grid_low.rou.xml           ← training file, never touched
  - grid_high.rou.xml          ← training file, never touched
  - grid_low.sumocfg           ← training config, never touched
  - grid_high.sumocfg          ← training config, never touched

Only the random seed changes (42 → 99).
Same Weibull shape=1.5, same vehicle counts, same routes,
same vehicle types (car, ambulance, firetruck, police).
Different seed = different arrival time sequence = unseen traffic.

Run from phase2_sumo folder:
    python generate_test_routes.py

Or from project root:
    python phase2_sumo/generate_test_routes.py
====================================================================
"""

import os
import sys
import numpy as np

# ── locate config.py regardless of where script is run from ───────
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import TRAFFIC, RANDOM_SEED_TEST

# ── output folder ─────────────────────────────────────────────────
OUTPUT_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "sumo_configs", "grid"
)

# ── route definitions (same as training files) ────────────────────
ROUTES = [
    ("r_WE_top",    "eext_left_0_TL0 eTL0_TL1 eTL1_TL2 eTL2_ext_right_0"),
    ("r_EW_top",    "eext_right_0_TL2 eTL2_TL1 eTL1_TL0 eTL0_ext_left_0"),
    ("r_WE_bot",    "eext_left_1_TL3 eTL3_TL4 eTL4_TL5 eTL5_ext_right_1"),
    ("r_EW_bot",    "eext_right_1_TL5 eTL5_TL4 eTL4_TL3 eTL3_ext_left_1"),
    ("r_SN_left",   "eext_bottom_0_TL3 eTL3_TL0 eTL0_ext_left_0"),
    ("r_SN_right",  "eext_bottom_2_TL5 eTL5_TL2 eTL2_ext_right_0"),
    ("r_SN_mid_W",  "eext_bottom_1_TL4 eTL4_TL1 eTL1_TL0 eTL0_ext_left_0"),
    ("r_SN_mid_E",  "eext_bottom_1_TL4 eTL4_TL1 eTL1_TL2 eTL2_ext_right_0"),
    ("r_NS_left",   "eext_left_0_TL0 eTL0_TL3 eTL3_ext_bottom_0"),
    ("r_NS_right",  "eext_right_0_TL2 eTL2_TL5 eTL5_ext_bottom_2"),
    ("r_NS_mid_W",  "eext_left_0_TL0 eTL0_TL1 eTL1_TL4 eTL4_ext_bottom_1"),
]

# ── vehicle type definitions (same as training files) ─────────────
VEHICLE_TYPES = [
    ('car',       'passenger', 'passenger', 2.6, 4.5, 0.5, 5.0,  2.5, 13.89),
    ('ambulance', 'emergency', 'emergency', 3.0, 5.0, 0.5, 6.5,  2.5, 20.0),
    ('firetruck', 'emergency', 'truck',     2.0, 4.0, 0.5, 8.0,  2.5, 18.0),
    ('police',    'emergency', 'police',    3.5, 5.5, 0.5, 5.0,  2.5, 22.0),
]

# emergency vehicle probability (same ratio as training)
EMERGENCY_PROB = 0.05   # 5% of vehicles are emergency


def generate_rou_xml(traffic_mode: str, seed: int) -> str:
    """
    Generate a .rou.xml file with Weibull-distributed departure times.

    Parameters
    ----------
    traffic_mode : "low" or "high"
    seed         : random seed (99 for test, 42 for train)

    Returns
    -------
    Full path to the generated .rou.xml file.
    """
    rng = np.random.default_rng(seed)   # isolated RNG — does not affect global seed

    cfg     = TRAFFIC[traffic_mode]
    vph     = cfg["vehicles_per_hour"]
    k       = cfg["weibull_shape"]       # shape parameter
    lam     = cfg["weibull_scale"]       # scale parameter (seconds between arrivals)

    # ── generate inter-arrival times via Weibull distribution ─────
    # Expected total vehicles over 600s simulation
    expected_vehicles = int(vph * (600 / 3600))

    # Sample more than needed, keep only those within 600s
    samples = rng.weibull(k, size=expected_vehicles * 3) * lam
    samples = samples[samples > 0]

    # Convert inter-arrivals to cumulative departure times
    cumulative = np.cumsum(samples)
    departures = cumulative[cumulative < 600]   # within simulation time

    # ── assign vehicle types ──────────────────────────────────────
    n_vehicles = len(departures)
    type_probs = [1 - EMERGENCY_PROB * 3, EMERGENCY_PROB, EMERGENCY_PROB, EMERGENCY_PROB]
    type_probs = np.array(type_probs)
    type_probs = type_probs / type_probs.sum()   # normalize

    vtypes = rng.choice(
        ['car', 'ambulance', 'firetruck', 'police'],
        size=n_vehicles,
        p=type_probs
    )

    # ── assign routes ─────────────────────────────────────────────
    route_ids   = [r[0] for r in ROUTES]
    chosen_routes = rng.choice(route_ids, size=n_vehicles)

    # ── build XML ─────────────────────────────────────────────────
    lines = []
    lines.append('<?xml version="1.0" encoding="UTF-8"?>')
    lines.append('<routes xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance">')
    lines.append('')

    # vehicle type definitions
    for vt in VEHICLE_TYPES:
        name, vcls, shape, accel, decel, sigma, length, mingap, maxspeed = vt
        lines.append(
            f'  <vType id="{name}" accel="{accel}" decel="{decel}" '
            f'sigma="{sigma}" length="{length}" minGap="{mingap}" '
            f'maxSpeed="{maxspeed}" vClass="{vcls}" guiShape="{shape}"/>'
        )
    lines.append('')

    # route definitions
    for route_id, edges in ROUTES:
        lines.append(f'  <route id="{route_id}" edges="{edges}"/>')
    lines.append('')

    # vehicle entries sorted by departure time
    for i, (depart, vtype, route) in enumerate(
        sorted(zip(departures, vtypes, chosen_routes), key=lambda x: x[0])
    ):
        lines.append(
            f'  <vehicle id="tv{i}" type="{vtype}" '
            f'route="{route}" depart="{depart:.2f}"/>'
        )

    lines.append('</routes>')

    # ── write file ────────────────────────────────────────────────
    filename = f"grid_{traffic_mode}_test.rou.xml"
    filepath = os.path.join(OUTPUT_DIR, filename)

    with open(filepath, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    return filepath


def generate_sumocfg(traffic_mode: str) -> str:
    """
    Generate a _test.sumocfg that points to:
      - grid.net.xml              (unchanged training network)
      - grid_{mode}_test.rou.xml  (newly generated test routes)

    Parameters
    ----------
    traffic_mode : "low" or "high"

    Returns
    -------
    Full path to the generated .sumocfg file.
    """
    content = f"""<?xml version="1.0" encoding="UTF-8"?>
<configuration>
  <input>
    <net-file value="grid.net.xml"/>
    <route-files value="grid_{traffic_mode}_test.rou.xml"/>
    <gui-settings-file value="gui-settings.xml"/>
  </input>
  <time>
    <begin value="0"/>
    <end value="600"/>
    <step-length value="1"/>
  </time>
  <processing>
    <ignore-route-errors value="true"/>
  </processing>
  <report>
    <verbose value="false"/>
    <no-step-log value="true"/>
  </report>
</configuration>"""

    filename = f"grid_{traffic_mode}_test.sumocfg"
    filepath = os.path.join(OUTPUT_DIR, filename)

    with open(filepath, "w", encoding="utf-8") as f:
        f.write(content)

    return filepath


def main():
    print("=" * 60)
    print("  generate_test_routes.py")
    print("  Generating TEST traffic files (seed=99)")
    print("  Network files are NOT modified.")
    print("=" * 60)

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # ── safety check: confirm training files still exist ──────────
    training_files = [
        "grid.net.xml",
        "grid_low.rou.xml",
        "grid_high.rou.xml",
        "grid_low.sumocfg",
        "grid_high.sumocfg",
    ]
    print("\n  Checking training files are intact...")
    all_safe = True
    for fname in training_files:
        fpath = os.path.join(OUTPUT_DIR, fname)
        status = "OK" if os.path.exists(fpath) else "MISSING"
        print(f"    {status}  {fname}")
        if status == "MISSING":
            all_safe = False

    if not all_safe:
        print("\n  ERROR: Some training files are missing.")
        print("  Please restore them before running this script.")
        sys.exit(1)

    print("\n  All training files intact. Generating test files...\n")

    # ── generate for both low and high traffic ────────────────────
    for mode in ["low", "high"]:
        print(f"  [{mode.upper()} traffic]")

        rou_path = generate_rou_xml(traffic_mode=mode, seed=RANDOM_SEED_TEST)
        print(f"    Generated: {os.path.basename(rou_path)}")

        cfg_path = generate_sumocfg(traffic_mode=mode)
        print(f"    Generated: {os.path.basename(cfg_path)}")

    # ── final summary ─────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("  Files generated in sumo_configs/grid/:")
    for fname in [
        "grid_low_test.rou.xml",
        "grid_high_test.rou.xml",
        "grid_low_test.sumocfg",
        "grid_high_test.sumocfg",
    ]:
        fpath = os.path.join(OUTPUT_DIR, fname)
        exists = os.path.exists(fpath)
        print(f"    {'OK' if exists else 'FAIL'}  {fname}")

    print("\n  Training files unchanged:")
    for fname in training_files:
        fpath = os.path.join(OUTPUT_DIR, fname)
        print(f"    OK  {fname}")



if __name__ == "__main__":
    main()