# steer

## How to read a method

Every steering method follows the same trail from config to code. Once you know this trail, you can read any method the same way regardless of what it actually does — the LOCATE/DIRECTION/STEER split and the file layout are identical across methods; only the logic inside `locate()`/`direction()` changes.

**1. Start at the config.** `configs/<method>.yaml` holds that method's own hyperparameters (e.g. how many sites to pick, the intervention strength, how many cross-validation folds). This is the method's dial set — read it first to know what's tunable before reading any code.

**2. `main.py` is the router, not the logic.** `python3 main.py <method> ...` looks up `<method>` in `main.py`'s `METHODS` dict, which just points at a package under `src/`. It loads that package's `utils/config.py::load_config` (parses the YAML into the generic `Config` plus the method's own config dataclass), then calls that package's `run.py::run(cfg, method_cfg, run_name, cache_dir)`. `main.py` never contains anything specific to a method — if you're trying to understand what a method *does*, you've already left `main.py` behind.

**3. `src/<method>/run.py` is the orchestration.** This is the method's entrypoint: it prepares whatever data the method needs (e.g. running the model once to collect activations, loading a dataset), builds one `src.wrapper.SteeringLLM` with that method's `locate`/`direction` functions bound in, and drives the overall loop (e.g. train/test splits, repeated folds, calling the shared evaluator). Read this file to see the *shape* of a run — how many times LOCATE/DIRECTION/STEER happen and on what data split — before diving into what each stage computes.

**4. `src/<method>/locate.py` and `direction.py` are where the method's actual idea lives.** These are the two files that make one method different from another:

- `locate.py` decides **where** in the model to intervene. It exports a `make_locate(...)` factory that binds whatever data/parameters this run needs and returns a `locate(llm) -> list[Site]` function — a `Site` is a generic "this layer, this module, this hook point, this slice of the tensor" address, with no method-specific shape. Read `locate()` to learn **how the method finds candidate locations** (a probe, a saliency score, a fixed rule — whatever it is, it ends with the same `Site` objects).
- `direction.py` decides **what vector to push**, given the sites LOCATE found. It exports `make_direction(...) -> direction(llm, sites) -> dict[Site, Push]`, one `Push` (a vector, already scaled) per site. Read `direction()` to learn **how the method decides the push's direction and magnitude** at each location.

Neither function touches the model's forward pass directly, registers a hook, or writes a generation loop — that's deliberate, see the next point.

**5. STEER is not in the method's folder — it's `src.wrapper.SteeringLLM`, shared by every method.** `SteeringLLM.run_fold(...)` is what actually calls `locate_fn(self)` then `direction_fn(self, sites)`, registers one hook per site (grouped by layer/module so sites sharing a hook point are applied together), adds `alpha * push` into the right slice of the live tensor during generation, and returns the generated rows. This part is identical for every method by construction — a method cannot have a different STEER, because STEER isn't something a method writes. If you want to know "how does the push actually get applied," read `src/wrapper.py`, not the method's own folder.

**6. `src/<method>/utils/` is supporting cast, not the method.** Prompt formatting, dataset loading, activation capture, the method's config dataclass — all the plumbing `locate.py`/`direction.py`/`run.py` lean on, kept out of the three files that actually define the method so those stay short and readable.

### The one-sentence version

`configs/<method>.yaml` sets the dials → `main.py` looks up the method and calls its `run.py` → `run.py` builds a `SteeringLLM` from that method's `locate.py`/`direction.py` → `SteeringLLM` (not the method) does the actual steering, the same way for every method.
