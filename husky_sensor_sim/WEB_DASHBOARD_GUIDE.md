# Husky Fault Dashboard — User Guide

A plain-language guide to the **🛰️ Husky Fault Dashboard** web page. It lets you
break the robot's sensors on purpose — while the simulation runs — and watch what
that does to where the robot *thinks* it is.

No coding, no commands. Just open the page and flip switches.

> Looking for the exact parameter list, units, and command-line equivalents?
> That's in [`FAULT_INJECTION.md`](FAULT_INJECTION.md). This guide is the friendly
> version.

---

## 1. What is this for?

The Husky robot figures out its position using three sensors:

- **Wheel encoders** — count how far each wheel turned.
- **IMU** — measures rotation and acceleration (which way it's facing, how fast it's turning).
- **GPS** — gives an absolute position outdoors.

In the real world these sensors get dirty, miscalibrated, knocked loose, or lose
signal. This dashboard lets you *simulate* those problems so you can see how well
the robot copes — and compare different position-estimation methods.

Everything you do here is **live** and **safe**: you're only changing the
simulated sensor feed. Hit **Reset** any time to go back to perfect sensors.

---

## 2. Opening the dashboard

Start it from a terminal:

```bash
ros2 launch husky_sensor_sim fault_web.launch.py
```

Then open **http://localhost:8080** in your browser. (Use `port:=9000` in the
command above if 8080 is taken.)

You'll see three **tabs** at the top — **Encoders**, **IMU**, **GPS** — one per
sensor. If a tab says *"offline"*, that sensor's injector isn't running yet;
start the full simulation and it'll come to life.

---

## 3. Reading the page

| What you see | What it means |
|---|---|
| **Tabs** (Encoders / IMU / GPS) | Pick which sensor to mess with. |
| A **red dot ●** on a tab | That sensor currently has a fault switched on. |
| **Active faults** bar (top) | A running list of every fault you've turned on, across all sensors. "all clean" means everything's healthy. |
| A **red-outlined box** | That part of the sensor has an active fault. |
| **Greyed-out** control | Switched off because a bigger fault overrides it (explained below). |
| **Reset this sensor** | Undo all faults on the *current* tab. |
| **Reset ALL** | Undo every fault on every sensor. |

### The three kinds of control

- **Mode buttons** (e.g. `none` / `dropout` / `stuck`) — pick exactly one. `none`
  means healthy; anything else is a hard failure.
- **Switches** — on/off faults. Blue = a normal on/off setting; red = "this is a
  fault and it's on."
- **Number boxes** — type a value and press **Enter** (or click away) to apply.
  `0` usually means "no fault."

### One important rule

A **hard failure** (a `dropout` or `stuck` mode, or turning `enabled` off) takes
over completely. When one is active, the smaller "distortion" knobs (noise, bias,
drift, etc.) grey out — because a dead sensor can't *also* be slightly noisy. Turn
the mode back to `none` and they come back.

---

## 4. The faults, explained

Below, each fault is described in everyday terms: **what it simulates** and **what
it does to the robot's position estimate.**

### 4.1 Encoders tab (wheel sensors)

Each of the four wheels — **front_left, front_right, rear_left, rear_right** — has
its own set of controls, so you can break one wheel at a time.

| Control | Real-world cause | What it does |
|---|---|---|
| **failure_mode → dropout** | Broken wire, dead encoder | That wheel reads zero. The robot thinks one side stopped, so its estimate veers off to that side. |
| **failure_mode → stuck** | Seized bearing, frozen firmware | The wheel's reading freezes at its last value. The estimate drifts as the real wheel speeds up or slows down. |
| **enabled (off)** | Master kill switch | Instantly kills that wheel — same as dropout, fastest way to "unplug" it. |
| **noise σ** | Dirty bearing, electrical noise | Adds random jitter to the wheel speed. Small = slightly shaky estimate; large = very noisy. |
| **bias** | Worn gear, miscalibration | A constant offset on the wheel speed. Makes the robot curve even when driving straight. |
| **scale** | Wrong wheel-size assumption, slippage | Multiplies the reading (1.0 = perfect, 1.05 = +5%). Distance estimate drifts off the longer you drive. |
| **spike** + **spike mag** / **spike prob** | Loose connector, interference | Random sudden jumps in the reading. Causes occasional position jolts. `prob` = how often, `mag` = how big. |

> **Try it:** Set `rear_left → dropout` and drive straight. Watch the robot's
> estimated path curve away from where it really is.

### 4.2 IMU tab (motion sensor)

The IMU has a **global** section (affects the whole sensor), six **axis** sections
(`gyro_x/y/z` for rotation, `accel_x/y/z` for acceleration), and two **sensor**
sections (`gyro`, `accel`) for spikes and saturation.

**Global failure modes:**

| Control | Real-world cause | What it does |
|---|---|---|
| **failure_mode → dropout** | Cable pull, power loss | The IMU stops sending data entirely. |
| **failure_mode → stuck** | Firmware hang, UART timeout | It keeps repeating its last reading forever. |
| **failure_mode → intermittent** | Flaky USB connection | Randomly drops messages. Use **intermittent drop prob** to set how often (e.g. 0.3 = 30% lost). |
| **enabled (off)** | Kill switch | Silently shuts the IMU off. |

**Per-axis faults** (on each `gyro_*` / `accel_*`):

| Control | Real-world cause | What it does |
|---|---|---|
| **noise σ** | Vibration, electrical noise | Random jitter on that axis. |
| **bias** | Calibration offset | A constant offset. On `gyro_z` this is the classic **heading drift** — the robot slowly thinks it's rotating when it isn't. |
| **scale** | Gain error | Multiplies the reading (1.0 = perfect). |
| **drift_rate** | Temperature change | The offset grows over time. Slow, creeping error. |
| **dead** | Dead sensor channel | Forces that one axis to zero. |

**Per-sensor faults** (on `gyro` and `accel`):

| Control | Real-world cause | What it does |
|---|---|---|
| **spike** + **spike mag** / **spike prob** | Knocks, interference | Random sudden jumps across all three axes of that sensor. |
| **saturation** + **sat limit** | Hitting the sensor's measurement limit | Clips readings so they can't exceed a maximum — e.g. very fast spins read too low. |

> **Try it:** Set `gyro_z → bias` to a small value (e.g. `0.017`) and drive
> straight. The robot's heading estimate slowly rotates away from reality.

### 4.3 GPS tab (absolute position)

GPS has a **global** section, three **axis** sections (`latitude`, `longitude`,
`altitude`, all in metres), and a **horizontal** section for the dramatic
city-street faults.

**Global failure modes:**

| Control | Real-world cause | What it does |
|---|---|---|
| **failure_mode → dropout** | Antenna unplugged, no satellites | GPS stops reporting. The robot loses its absolute position fix. |
| **failure_mode → stuck** | Receiver hang | Position freezes at the last fix. |
| **failure_mode → intermittent** | Patchy sky view | Randomly drops fixes (set **intermittent drop prob**). |

**Per-axis faults** (`latitude` / `longitude` / `altitude`, in metres):

| Control | Real-world cause | What it does |
|---|---|---|
| **noise σ** | Normal GPS wobble | Random scatter around the true position. |
| **bias** | Ionospheric error, standing multipath | A constant offset in one direction. |
| **drift_rate** | Losing differential correction | The offset grows steadily over time. |
| **dead** | Stuck channel | Freezes that axis at its last value. |

**Horizontal faults** (the headline GPS problems):

| Control | Real-world cause | What it does |
|---|---|---|
| **multipath spike** + **spike mag** / **spike prob** | Signal bouncing off buildings (urban canyon) | Random position scatter in random directions — the classic "city GPS is all over the place" effect. |
| **jump** + **jump mag** / **jump prob** | Losing an RTK fix | A sudden, sustained leap to a wrong position. `jump prob = 0` means one persistent jump; higher values re-roll the jump repeatedly. |

> **Try it:** Turn on **multipath spike** with `spike mag` ≈ 15 and `spike prob`
> ≈ 0.1 to recreate driving between tall buildings.

---

## 5. Suggested experiments

1. **Baseline first.** With everything clean, drive around and note how close the
   estimate tracks the true path.
2. **One fault at a time.** Inject a single fault, watch the effect, then **Reset
   this sensor** before trying the next. This makes each effect easy to see.
3. **Compare estimators.** Run the path/error plotters alongside (see the main
   `README.md`) to see which position-estimation method copes best with each
   fault.
4. **Combine faults.** Once you understand them individually, stack a few (e.g.
   wheel noise + GPS multipath) to simulate a genuinely rough environment.

---

## 6. Quick troubleshooting

| Problem | Fix |
|---|---|
| A tab says **"offline"** | Start the simulation — the injector node for that sensor isn't running yet. |
| **"dashboard disconnected"** at the top | The `fault_web` node stopped. Relaunch it. |
| A control is **greyed out** | A hard failure mode or `enabled=off` is overriding it. Set the mode back to `none` (or `enabled` on). |
| I reset a **drift_rate** but the error is still there | Drift that already built up only clears when the injector node restarts — resetting just stops *new* drift. |
| Nothing happens when I type a number | Press **Enter** or click outside the box to apply it. |
</content>
