# Carlab final project: Yahboom STM32 balance car

Goal: the robot balances itself and takes steering/speed commands from an
onboard Jetson Nano. The firmware is Yahboom's factory balance code, built
with GCC on macOS so you can change it.

## What's here

```
firmware/                 the code you edit and flash
  APP/  BSP/  Core/       Yahboom's balance-car source (HAL version)
  Drivers/                ST's HAL + CMSIS drivers (STM32CubeF1 v1.8.5)
  STM32F103RCTX_FLASH.ld  linker script: where code/RAM live on the chip
  Core/Startup/*.s        startup code: runs before main(), sets up RAM
  stm32_Balance_Car_HAL.ioc   CubeMX pin config (reference only)
  prebuilt/               Yahboom's factory .hex files (known-good fallback)
  Makefile                build / flash / monitor commands
tools/drive.py            drive the robot from the keyboard (Bluetooth or USB)
tools/log_robot.py        record the robot's telemetry over USB into logs/
sim/                      MuJoCo simulation of the robot (see "Simulation")
cad/                      3D-printed Jetson case + camera mast (see "Enclosure (CAD)")
logs/                     telemetry recordings (not in git)
.vscode/                  VS Code tasks + IntelliSense config
vendor/                   original downloads, untouched (not in git)
```

## Installed tools

| Tool | Where | Used for |
|---|---|---|
| Arm GNU Toolchain 15.3 (`arm-none-eabi-gcc`) | `~/opt/arm-gnu-toolchain-15.3.rel2-darwin-arm64-arm-none-eabi/` | compiling |
| `stm32flash` | Homebrew | writing firmware over the USB-C port |
| `picocom` | Homebrew | serial monitor |
| VS Code + C/C++ extension (+ Cortex-Debug for later) | `/Applications` | editing |
| `pyserial`, `bleak` | python.org Python 3.12 (what VS Code's terminal runs) and miniforge | USB / Bluetooth control in `tools/drive.py` |
| `mujoco` (3.2.4 in python.org Python, pinned by another project there; 4.0.1 in miniforge) | pip | simulation in `sim/` |

Optional: to use the compiler from your own terminal, add this to `~/.zshrc`:
`export PATH="$HOME/opt/arm-gnu-toolchain-15.3.rel2-darwin-arm64-arm-none-eabi/bin:$PATH"`
(The Makefile doesn't need it.)

## Getting started (tonight)

1. **Open the project:** `code ~/carlab_final_project`.
   Press **Cmd+Shift+B** to build. You should see the size table at the end.
2. **Save a baseline in git:** `git add -A && git commit -m "Factory firmware, GCC build"`.
3. **Charge the 12V battery.** The buzzer alarm means < 9.6V or the power
   switch is off and the board is on USB power only.
4. **Plug the board's USB-C port into the Mac** (data cable). Run `ls /dev/cu.*`.
   A new `/dev/cu.wchusbserial…` or `/dev/cu.usbserial-…` should appear.
5. **Find the boot sequence** (once): Cmd+Shift+P → *Run Task* →
   **Find boot sequence**. It only reads the chip ID. Copy the working value
   into `BOOT_SEQ ?=` in `firmware/Makefile`. If the board seems stuck
   afterwards, press its RESET button.
6. **Back up the factory flash:** Run Task → **Back up robot flash**.
7. **Flash your own build:** Run Task → **Flash firmware to robot**.
   (If anything misbehaves, **Flash Yahboom factory firmware** restores it.)
8. **Balance:** battery charged, power switch on. Standard Mode is the
   default at power-up, so with no OLED just don't turn the wheels. Press
   **KEY1** once (selects the mode), hold the robot upright, press **KEY1**
   again (or set it down upright) and let go. Picking it up stops the motors;
   setting it down upright restarts them.
9. **Move it (Bluetooth, no cable):** Run Task → **Drive robot (Bluetooth)**
   (`python3 tools/drive.py`). The first time, macOS asks whether VS Code may
   use Bluetooth: click Allow. It scans, connects to the robot's BLE module
   and logs details to `tools/bluetooth.log`.
   Hold a key to move, let go to stop: Up/Down arrows forward/back,
   Left/Right arrows turn, `,` / `.` spin, space stop, x quit. (Terminals
   don't report key releases, so the script treats "macOS auto-repeat
   stopped" as released; a single tap moves for about 0.5 s.)
   Over the cable instead: **Drive robot (USB cable)** (`drive.py --usb`;
   our firmware change makes USART1 feed the same packet parser, see
   `BSP/Usart1/bsp_usart.c`).
   **Careful:** the robot keeps doing the last command if the link drops
   (out of range, script killed). There is no timeout in the firmware yet.

## Daily loop

Edit → **Cmd+Shift+B** (build) → Run Task **Flash firmware to robot** →
Run Task **Serial monitor** (quit: Ctrl-A, Ctrl-X). The monitor also shows the
telemetry lines (`T,...`, 100 per second); set `TELEMETRY_EVERY` to 0 to quiet it.
Same from a terminal: `cd firmware && make`, `make flash`, `make monitor`.

## Simulation (MuJoCo)

Run Task → **Simulate robot (MuJoCo)** (`mjpython sim/balance_sim.py`). A 3D
window opens and the robot balances. Drive it with the same keys as the real
robot, typed into the VS Code terminal (keep the terminal focused, not the 3D
window). In the 3D window: Backspace resets, Space pauses, Ctrl + right-drag
on the robot pushes it. On macOS the viewer needs `mjpython` instead of
`python3`; it comes with the `mujoco` package.

Run Task → **Check simulation (no window)** (`python3 sim/balance_sim.py --check`)
runs a scripted drive and prints tilt, speed and turn for each step. Run it
after changing gains.

- `sim/balance_car.xml`: the robot model, built from Yahboom's URDF
  (`STM32-V2-V1.SLDASM.urdf`, from the ROS version of this chassis).
- `sim/balance_sim.py`: `Firmware` is a line-by-line Python copy of the 5 ms
  loop in `APP/app_control.c` (Normal mode gains, dead-zone compensation,
  40° motor cut-off). `Robot` converts the simulation into the firmware's
  units: degrees, raw gyro counts (16.4 per °/s), encoder counts (1320 per
  wheel turn).

How close it is: driving speed comes out at 0.48 m/s, which is what the
firmware's target works out to. A 0.5 s turn tap gives about 54°; the real
robot does about 45°. Not modelled: the Kalman filter and sensor noise (the
sim uses the true angle), battery voltage, pick-up detection. Guessed, so
weigh/measure your robot and change them in `balance_car.xml`: body mass
(0.9 kg) and centre of mass (40 mm above the axle), motor rotor inertia
(`armature`). Also guessed: the motor driver's dead zone (`DRIVER_DEAD_ZONE`
in `balance_sim.py`).

### Logging the robot and comparing it with the sim

The firmware sends one CSV line every 10 ms on the USB-C port: tilt, gyro,
encoders, each PID term, motor PWM, battery voltage and loop latency.
`Telemetry_Send()` in `APP/app_control.c` sends it; `TELEMETRY_EVERY` sets
the rate (0 = off). The columns are listed in `tools/log_robot.py`.

1. Flash the firmware, plug in the USB cable, Run Task → **Record robot log
   (USB cable)**. It prints a live status line.
2. Start the robot (KEY1 twice) and let go. The recorder shows nothing
   until the first press, because the control loop starts only then. The
   power switch must be on too: on USB power alone the battery reads about 5 V,
   and below 9.6 V the motors stay off. Drive with Run Task → **Drive
   robot (Bluetooth)** in a second terminal. A useful run: stand still 10 s,
   hold forward 2 s, wait, tap Right once, wait, give it a gentle push.
3. Ctrl-C the recorder. The log is in `logs/robot_<date>_<time>.csv`.
4. Open that CSV in VS Code and Run Task → **Compare open log with sim**
   (`python3 sim/compare.py logs/<file>.csv`). The sim replays the same
   commands from the moment the motors came on, then prints max tilt,
   speed, turn angle and wobble frequency per command, robot vs sim, and
   saves `logs/<file>_vs_sim.png`.

Change the guessed numbers in the model until the two match, not the gains.
The cable pulls on the robot a little, so keep it slack. If the turn rates
come out with opposite signs, the real gyro's z axis is the other way round
from the sim's; flip `gyro_turn` in `Robot.tick()`.

The meshes come from github.com/Chenghao-Zheng/carerobot_slam_ros2, a copy of
Yahboom's ROS files with no license, so don't republish them. The body mesh
is the ROS version (it has a lidar on top), reduced to 25k triangles to fit
MuJoCo 3.2's 200k limit. The wheels are unchanged.

## Enclosure (CAD)

`cad/enclosure.py` builds a Jetson Orin Nano dev-kit case with the ELP USB
camera on a 5" tilting mast (lens axis 127 mm above the lid). Every
dimension is a constant at the top of the file.

```
python3 -m venv cad/.venv && cad/.venv/bin/pip install -r cad/requirements.txt
cad/.venv/bin/python cad/enclosure.py     # -> cad/out/*.stl, *.step, *.3mf, all_parts.3mf (one plate), assembly.step, previews
cad/.venv/bin/python -m pytest cad -q     # fit checks against the real camera STEP
```

STLs come out already in print orientation (no supports needed); PETG or PLA,
3 walls, 20% infill.

Hardware:

| Qty | Part | Where |
|---|---|---|
| 4 | M2 x 20 socket/pan head | camera front -> through PCB -> self-tap into back cover |
| 1 | M3 x 20 bolt + M3 nut | tilt pivot (nut sits in the hex pocket; tighten to hold the angle) |
| 4 | M3 x 10 bolt + M3 nut | stand base -> lid (nuts in the pockets under the lid) |
| 4 | M3 x 10 self-tapping (or machine screw) | lid -> corner pillars |
| 4 | M2.5 x 6 self-tapping | Jetson board -> tray standoffs |

The Jetson mounting holes and port positions were scaled off NVIDIA's
carrier-board drawings (SP-11324-001, +-1 mm). Check `JETSON_HOLES` and
`IO_PORTS` against your board with calipers before printing the tray.

## Where the balance code is

| File | What it does |
|---|---|
| `APP/app_control.c` → `HAL_GPIO_EXTI_Callback` | The control loop. Runs each time the MPU6050 signals new data; reads encoders, runs the PID loops, sets motor PWM |
| `APP/PID/pid_control.c` | `Balance_PD` (upright), `Velocity_PI` (speed), `Turn_PD` (steering) and their gains |
| `BSP/Bluetooth/app_bluetooth.c` | `deal_bluetooth` collects `$...#` packets, `Protocol` parses them into movement commands / PID updates |
| `BSP/myenum.h` | Movement states (`enRUN`, `enBACK`, …) and mode list |
| `APP/mode/app_mode.c` | Mode selection menu and per-mode gains |
| `BSP/Usart1/bsp_usart.c` | USART1 = the USB-C port (115200): drive commands in, telemetry out. This is where Jetson commands will come in |

## Notes

- Build flags match Yahboom's CubeIDE Debug build (`-O0 -g3`). Our binary
  is within 0.2% of theirs; the small difference is GCC 15 vs their 12.3.
- 6 source files had Chinese comments in GBK encoding; they were converted
  to UTF-8 (comments only, the compiled binary is byte-identical).
- The build prints 7 warnings, all in Yahboom's code and also present in
  their build. One is real: `APP/APPLidar/app_lidar_car.c:482` ends a `//`
  comment with `\`, which also comments out the next line. Only matters for
  the lidar wall-follow mode.
- Opening the USB serial port may reset the board, because DTR/RTS are wired
  to RESET/BOOT0 for flashing. `make monitor` keeps both lines idle; in
  Python set them before opening:
  `s = serial.Serial(); s.port = PORT; s.baudrate = 115200; s.dtr = False; s.rts = False; s.open()`

## Flashing troubleshooting

- **The board needs a USB-A connection.** Its USB-C socket has no 5.1k
  resistors on the CC pins, so a Mac's USB-C port never switches on with a
  C-to-C cable (the board doesn't appear at all). Use a USB-C→USB-A
  adapter or hub on the Mac plus a USB-A→USB-C cable. The Jetson's USB-A
  ports are fine.
- **The board needs WCH's driver on macOS.** The USB chip is a CH340K
  (`1a86:7522`); macOS's built-in driver only covers `7523`/`55d4`. Install
  CH34XSER_MAC.ZIP from wch-ic.com and allow its driver extension in
  System Settings. The port then appears as `/dev/cu.wchusbserial…`.
- `No board found`: wrong cable (charge-only) or port didn't enumerate.
  Check `system_profiler SPUSBDataType` for "USB Serial" / `0x1a86`.
- `Failed to init device` for every boot sequence: turn the power switch
  on, close any open serial monitor, try another USB port. Then compare the
  DTR/RTS wiring in Yahboom's schematic (Drive → Hardware-Info → SCH) with
  the `BOOT_SEQ_CANDIDATES` in the Makefile.
