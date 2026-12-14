"""
ajslice.battery — the built-in battery model check (v1.2, item 9) and the lookup of the unit cells' transport values.

Qt-free.  Importing this package never imports PyBaMM (it is imported lazily, inside `model`, after the telemetry
switch in `_env`), so the app starts as fast as before.

    params.default_params()          the editable parameter set, each value with its source
    tiers.tiers_from_design(...)      design -> per-tier thickness, porosity and transport efficiency
    model.evaluate(...)               rate curve, critical thickness, per-tier use  (needs PyBaMM)
    worker.start(...)                 the same, in a separate process with progress and cancel

Every number is a model result (ours), "model, not calibrated to your ink".
"""
