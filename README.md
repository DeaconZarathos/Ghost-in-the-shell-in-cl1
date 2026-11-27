# Ghost in the Shell: Cyborg Shell Interface

A small closed-loop game for the Cortical Labs CL SDK. A "ghost" dodges falling
obstacles; spikes from motor channels move it, and its position is fed back to the
culture as stimulation. A hit produces unpredictable "negative" feedback.

> **Status: prototype.** Tested only on the `cl-sdk` simulator (random data, ignores
> stimulation) and on a built-in simulated culture. **Not yet tested on a CL1.**
> Testers and feedback are very welcome (see below).

## How it works

- **Control:** spikes on channels 48-51 move the ghost left, 52-55 right
  (more spikes on one side wins; a tie or no spikes = hold).
- **Stimulation, no hit:** one channel in 8-15 encodes the ghost's position (1 uA);
  one in 16-23 encodes the obstacle's relative position (1 uA, burst grows with proximity).
- **Stimulation, hit:** 12-24 random channels at 2 uA with random bursts
  (unpredictable feedback, inspired by predictability-based protocols such as DishBrain).
  Current is capped at 3 uA.
- **Modes:** with the SDK connected the real (or simulator) loop is used; the SDK loop runs
  in its own thread and the game reads accumulated spikes. If `cl` is missing or fails, it
  falls back to a simulated culture and says so.
- **Logging (both modes):** `registros/sesion_<date>/` with `actividad.csv` (one row per tick,
  all 64 channels, source REAL/SIM, action, stim, hit), `episodios.csv`, `resumen.json`.

## Honest limitations

- The ~90% dodge rate in `--sim` mode comes from a toy plasticity model, **not neurons**.
- With real neurons the program does not modify anything; it only stimulates and records.
- Stimulation parameters (1 uA / 2 uA, ~33 Hz, bursts at 100 Hz) are guesses, not validated.
- SDK calls (`StimDesign`, `ChannelSet`, `BurstDesign`, `loop`) follow the public docs but
  are untested on hardware.
- The `UNUSED_CHANNELS` set is an assumption; check it against your array.

## Run

```
pip install numpy           # plus the Cortical Labs SDK
python ghosts.py            # GUI, real if the SDK connects
python ghosts.py --sim      # force the simulated culture
python ghosts.py --headless 20000 --sim            # no window
python ghosts.py --headless 20000 --sim --no-learning   # control run
```

Replay a recording through the simulator (real spikes, but they will not react to stimulation):

```
set CL_SDK_REPLAY_PATH=C:\path\to\recording.h5     # Windows
set CL_SDK_REPLAY_START_OFFSET=0                   # optional, reproducible start
python ghosts.py
```

## Help wanted

- **CL1 owners:** does it stay in REAL mode? Any `[ERROR] stim` lines? Do channels 48-55
  respond? Sharing `actividad.csv` / `resumen.json` would be great.
- **H5 recordings** to test reading and logging locally.
- Advice on safe stimulation parameters.

## References

- Kagan et al. (2022), "In vitro neurons learn and exhibit sentience when embodied in a
  simulated game-world", *Neuron*. Inspiration for the predictable vs. unpredictable feedback.
- Cortical Labs SDK documentation: https://com-corticallabs-docs.pages.dev/cl

## License

MIT. See `LICENSE`. Please keep the copyright notice.
