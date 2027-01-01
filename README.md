# Mooswald driving simulator

Drive through Mooswald, a real district of Freiburg in Germany, or let [openpilot](https://github.com/commaai/openpilot) drive. The streets, lane markings, houses and trees come from open aerial photos, laser scans and maps. It runs in the browser with Three.js, and a small Python bridge connects it to openpilot's own simulator interface.

![Paduaallee as openpilot sees it](docs/dashcam.jpg)

This is a hobby project and not connected to comma.ai. It is for tests on the computer only: nothing here says how openpilot behaves on a real road.

## Drive yourself

Needs Node.js 22 or newer.

    npm install
    npm run dev

Open the address it prints. W A S D drive, Space brakes hard, C changes the camera, R goes back to the start. The start screen also sets how much traffic there is. 4, 5 and 6 start [test situations](#test-situations).

## Let openpilot drive

Made for Linux with a fast graphics card. Developed against openpilot commit `8acf040` (24 December 2026). Other versions may name their cameras or modules differently. On a PC openpilot runs its small driving model on the processor through tinygrad, on a single core; the big one is only for comma's external graphics unit. On a laptop that takes about 0.6 s per picture instead of the 50 ms there are, and openpilot never becomes ready. So the bridge can run the very same model file with onnxruntime instead, on several cores in about 20 ms (`--onnx`, step 3). `python bridge/check_modeld_onnx.py` compares the two.

**1. Set up openpilot once**, as in its own [guide](https://github.com/commaai/openpilot/tree/master/tools):

    git clone https://github.com/commaai/openpilot.git ~/openpilot
    cd ~/openpilot
    git checkout 8acf040
    tools/op.sh setup
    source .venv/bin/activate
    scons -u -j4
    uv pip install onnxruntime

If the build says "LLVM not found", install LLVM (`sudo apt install llvm`) and build again. Without it the driving model is left out.

**2. Build the simulator once.** Chrome or Chromium has to be installed too.

    git clone https://github.com/timfmartin/mooswald-driving-sim.git ~/mooswald-driving-sim
    cd ~/mooswald-driving-sim
    npm install
    npm run build

**3. Start both**, each in its own terminal:

    cd ~/openpilot && source .venv/bin/activate
    BLOCK=modeld ./openpilot/tools/sim/launch_openpilot.sh

and

    cd ~/openpilot && source .venv/bin/activate
    python ~/mooswald-driving-sim/bridge/run_bridge.py --onnx

A window opens and shows what the dashcam sees. openpilot engages by itself once it is ready; otherwise press **2**. From a standstill the model waits, as in the car: tap **W** to get going. The gas overrides openpilot while it is pressed, and openpilot drives on when you let go.

For openpilot's own modeld leave out both `BLOCK=modeld` and `--onnx`.

| Key | |
|---|---|
| 2 | engage; while engaged: slower |
| 1 | faster |
| 3 | cancel |
| W A S D | drive yourself; S also ends openpilot's control |
| Z, X | indicator left, right |
| 4, 5, 6 | [test situations](#test-situations) (window only) |
| C | show the other camera (window only) |
| R | back to the start |
| I | ignition |
| Q | quit (terminal only; closing the window works too) |

Where nothing else is said, the keys work in the window and in the terminal.

Useful options: `--start padua` (all places are in `src/starts.ts`), `--traffic none` (or `light`, `normal`, `dense`), `--graphics Medium`, `--no_wide` for one camera instead of two, `--onnx other.onnx` for another driving model of the same kind, `--onnx_threads`, `--record drive.mp4` and `--to padua` (both below), `--openpilot <folder>` if it is not in `~/openpilot`. `--help` lists the rest.

### Record a video

    python ~/mooswald-driving-sim/bridge/run_bridge.py --onnx --record drive.mp4

saves what openpilot sees, with what it makes of it drawn on top as on its own screen:

- the planned path, green while openpilot drives, grey while it is overridden or off
- lane lines in white, the brighter the surer the model; road edges in red
- a panel with openpilot's state, speed, steering wheel, the curve it wants and its warnings

The pictures are the road camera's, taken from openpilot itself: exactly what the driving model got, at half size (964 × 604). The video runs at 20 frames per second. When the page delivers fewer, pictures are shown twice, so the video keeps time with the drive. The file is finished when the bridge ends. The recorder runs at low priority, so a busy computer costs the video pictures, not the drive. It uses ffmpeg, which openpilot's Python environment already has. `python bridge/mooswald/record.py drive.mp4` records on its own until Ctrl+C, for example next to a bridge that was started without `--record`.

### Drive to a place

    python ~/mooswald-driving-sim/bridge/run_bridge.py --onnx --start sundgau --to elsaesser

plans a route like a navigation system and has openpilot follow it. The destination is one of the places in `src/starts.ts`, or a point in the scene's metres such as `--to=-850,466` (with `=` when it begins with a minus).

openpilot 1.0's driving model has no input for a route. What it does take is a *desire*: turn left or right, change lanes left or right. openpilot itself only uses that for lane changes the driver starts with the indicator. Here the bridge sends the route as openpilot's own `navInstruction` message, and `modeld_onnx.py` asks the model for the next maneuver:

- **Turns** 35 m before the turn. Asked to turn, the model slows down and takes the next opening on that side, so it is only asked once the car has passed any branch to that side before the turn. Asked 80 m early in a test, it took the wrong opening.
- **Lane changes** from where the change can begin until the car is in the other lane. Not every lane of a road is in the network: when the car drives more than 2.2 m beside its route's lane, it is also asked to change back into it, except around turns.
- **Nothing** while the route goes straight on. There the model picks its own way, and now and then it turns off by itself.

When the car leaves its route for a second, the bridge plans a new one. At the destination it switches openpilot off and brakes to a stop; press 2 to drive on. With `--record`, a sign at the top right shows the next maneuver, framed in blue while the model is asked for it.

Routes use the lanes of the main roads (`public/world/lanes.json`). Lanes that run side by side are found from their shapes. Not every place can be reached from every other one, because lanes end at the edge of the district. Only `--onnx` passes the route to the model; openpilot's own modeld does not take it.

How well it drives depends on the model, and on the lanes in the network. In the first tests, on the way from Sundgauallee into Paduaallee, the model was asked at the right moment and turned, but from the wrong lane: the network has no separate turn lanes, so the route could not ask it to move into the right-turn lane first. Once stopped, the model seldom sets off again by itself; the driver has to tap the gas.

### Graphics card

openpilot expects 20 pictures per second from two cameras with 1928 x 1208 pixels each. The window shows the rate that is reached, and the terminal says which graphics chip draws. If that is not the fast one:

- `nvidia-smi` must list the card. If not, install NVIDIA's driver.
- On laptops with two chips the bridge asks for the NVIDIA one. If that does not help, run `sudo prime-select nvidia` and log in again, or try `--browser_arg=--use-angle=vulkan`.
- `chrome://gpu` shows whether WebGL is accelerated.

If the pictures still come too late, use `--graphics Medium`, then `--no_wide`.

## Traffic

Other cars drive on the main roads, in the lanes measured from the aerial photo: about 110 with `light` traffic, 210 with `normal` and 300 to 370 with `dense`. They

- keep their distance, each driver a little differently, and keep to the speed limits and slow down for curves,
- stop at red lights, give way at junctions and let each other merge,
- show brake lights and indicators,
- see your car, brake for it and wait behind it. They do not change lanes to overtake.

R and every new start begin with the same cars in the same places, so a test can be repeated. How the traffic goes on from there also depends on what your car does. Hitting a car stops yours and is reported as a collision.

## Test situations

| Key | What happens |
|---|---|
| 4 | The car ahead brakes hard until it stands. If there is none, a new one drives ahead for a few seconds first. |
| 5 | A car overtakes and pulls in just in front of you. |
| 6 | A car with hazard lights stands in your lane. |

Each one waits for a suitable moment: at least 20 km/h, a main road, no junction or traffic light in the way. If none comes within 40 seconds it gives up and says why. The same key again calls it off while it waits. Cutting in needs a second lane, or an empty one on the other side of the road, so it works best on Paduaallee and Granadaallee. All three also work with `--traffic none`.

The window and the terminal show how it went:

    Car ahead brakes hard: no contact, closest 3.8 m (braked with up to 3.4 m/s²)
    Car stands in the lane: COLLISION at 45 km/h (braked with up to 0.0 m/s²)

The car ahead brakes with 5 m/s², above 65 km/h with 4. From openpilot's normal distance that can just be managed with the 3.5 m/s² openpilot brakes with at most.

## How it works

    page: car, scene, two dashcams  --- pictures (NV12) and car state -->  bridge (Python)  -->  openpilot
                                    <-- steering, throttle, brake -------

- The bridge holds each answer back until the next picture is due, so the page runs at exactly 20 pictures per second and one simulated second is one real second.
- The cameras have the focal lengths, size and mounting height that openpilot assumes. Position and heading are sent as real GPS coordinates.
- openpilot sees the other cars only through the cameras: there is no radar in the simulator.
- The car steers and understeers like the Honda Civic 2022 that openpilot believes it is in.
- At the edge of the district, about 2 km across, the car goes back to the start and openpilot is switched off.

| Folder | |
|---|---|
| `src/` | the page: `vehicle.ts` car, `cameras.ts` dashcams, `traffic.ts` the other cars, `situations.ts` test situations, `link.ts` connection to the bridge, `world/` the district |
| `bridge/` | connection to openpilot |
| `public/` | the finished district and textures |
| `pipeline/` | makes the district from open data |

Tests of the bridge, without openpilot or a browser: `python3 -m unittest discover bridge/tests` (needs numpy; the recorder's tests also Pillow and ffmpeg). Two checks of the navigation messages need openpilot's Python environment, and no openpilot running, because they send on its message bus: `python -m unittest discover bridge/tests -p test_navigate.py`.

## Limits

- Other cars drive on the main roads only, not in the side streets. There are no buses, trucks, cyclists or people on foot. Traffic lights change, all with the same simple cycle. Since version 1.0 openpilot is meant to stop at red ones on supported cars; whether it does so in here is not tested.
- Only the main roads have measured lane markings. Side streets have none, as in reality for most of them.
- Always sunny and dry.

## Build the district again

Not needed for driving. It downloads a lot of data and takes a while.

    pip install numpy pyarrow pyproj shapely scipy pillow opencv-python-headless mapbox_earcut jax optax
    cd pipeline
    ./fetch.sh geo                                                   # state data: heights, aerial photo, house shapes, streets
    python3 -I city_model_fetch.py geo                               # the city's house model with aerial facade pictures
    python3 city_model.py geo city.pkl                               # all houses in one file
    python3 measure.py geo city.pkl work                             # fit of the house shapes, hidden places, roof pictures
    python3 facade_net.py train work/patches.npy net.npz 40          # small network that finds windows, shutters, doors, balconies
    python3 houses.py read city.pkl work/surf.npy light.json net.npz work/readings.pkl  # reads all facades, about 25 minutes
    python3 build_world.py geo work ../public/world                  # houses, streets, trees, hedges
    python3 -B lanes.py work/streets.pkl geo/ov_segment.parquet ../public/world  # lanes for the traffic, from the measured markings
    node trees/bake.cjs <folder with trees/index.html and ez-tree>   # tree models -> raw.json
    python3 -I make_assets.py raw.json <ez-tree package> ../public   # trees and textures
    ./buildcars.sh                                                   # models of the cars, about two minutes

## Data and credits

These have to stay visible wherever the simulator is shown:

- Buildings, terrain, surface heights, aerial photo: LGL, www.lgl-bw.de, [dl-de/by-2-0](https://www.govdata.de/dl-de/by-2-0), modified
- House shapes and facades: Datengrundlage: Stadt Freiburg, www.freiburg.de, [dl-de/by-2-0](https://www.govdata.de/dl-de/by-2-0), modified
- Streets, paths, trees, water, lamps, traffic lights: © [OpenStreetMap](https://www.openstreetmap.org/copyright) contributors (ODbL), via Overture Maps Foundation
- Tree models, bark, leaves, grass: [ez-tree](https://github.com/dgreenheck/ez-tree) (MIT, see `THIRD_PARTY.md`)
- Typeface: Barlow Semi Condensed (OFL)

The cars are drawn from typical dimensions, without names or badges. All number plates are invented.
