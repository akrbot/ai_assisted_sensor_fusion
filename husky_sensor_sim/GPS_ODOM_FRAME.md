# GPS odometry frame alignment (`gps_odom`)

This note explains the `yaw_offset` set on the `gps_odom_clean` / `gps_odom_noisy`
nodes in `husky_bringup/launch/sim.launch.py`, and why it is needed.

## TL;DR

The Gazebo GPS sensor publishes `/gps/fix` with **latitude/longitude rotated
180° from the ENU world frame**. `gps_odom` is therefore launched with:

```python
'yaw_offset': 3.141592653589793   # π
```

This rotates the projected `(east, north)` by 180° so the published
`/odometry/gps_*` position matches the Gazebo world / `map` frame (i.e. ground
truth). Without it, the GPS odometry comes out as the **negative** of the true
position — the robot drives along +x, GPS reports −x.

## How the bug presents

With the robot stationary, `/odometry/gps_clean` jitters around a point ~0.7 m
off ground truth — that part is just the GPS sensor's Gaussian noise
(`stddev 0.5 m` in `husky_description/urdf/gps.xacro`) plus a one-time origin
latch offset, and is expected. The real defect only shows up **while moving**:
the GPS position tracks in the opposite direction to ground truth.

## Root cause (verified)

Measured live, with the robot at world position `(-7.07, 4.44)`:

| quantity                                   | value            |
| ------------------------------------------ | ---------------- |
| Ground truth (`/gazebo/model_states`)      | `(-7.07,  4.44)` |
| Raw `/gps/fix` projected from world datum  | `(+6.77, -5.10)` |

The raw fix — projected directly from the world datum, **bypassing
`gps_odom`** — is the exact negative of the true position. So the inversion
lives in the raw sensor stream, not in the converter.

`gazebo_ros_gps_sensor` projects the sensor's world pose through Gazebo's
`SphericalCoordinates`. With the world's `spherical_coordinates`:

```xml
<world_frame_orientation>ENU</world_frame_orientation>
<heading_deg>0.0</heading_deg>
```

(see `husky_bringup/worlds/empty.world`) this combination emits lat/lon that
*decrease* as the robot moves East/North — a net 180° rotation between
`/gps/fix` and the ENU world.

## Why automatic alignment does not catch it

`gps_odom` can derive the ENU→map yaw automatically from
`yaw_offset = ref_odom_yaw − imu_yaw`. But in this sim both the wheel odom and
the IMU report the robot's **true map heading** (measured identical, 337.6°);
neither reflects the GPS frame's 180° flip. The formula therefore yields 0° and
applies no rotation. The flip is invisible to the heading sources, so it must
be supplied explicitly — hence the fixed `yaw_offset = π`.

## Alternative fix (not used)

Setting `<heading_deg>180.0</heading_deg>` in `empty.world` corrects the raw
fix at the source and would let the automatic alignment work. It was **not**
chosen because `heading_deg` also re-references the IMU's absolute heading
(`initial_orientation_as_reference:=false`), which risks perturbing the already
validated local EKF. The `yaw_offset` override is localized to the GPS path and
leaves IMU/EKF untouched.

## If the spawn orientation or world datum changes

`yaw_offset = π` is specific to this world/spawn. If you change the spawn pose
or `heading_deg`, re-measure: drive the robot, compare `/odometry/gps_clean`
against `/gazebo/model_states`, and set `yaw_offset` to the rotation that aligns
them (0 if they already agree).
