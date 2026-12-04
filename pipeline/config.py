"""Dataset config: one YAML file per dataset.

Top-level defaults live here; each step module keeps its own section defaults in a
module-level ``DEFAULTS`` dict and passes it to ``load_config`` so step settings are
documented next to the code that uses them.
"""

import argparse
import copy
import importlib
import json
import sys
from pathlib import Path

import yaml

DEFAULTS = {
    "name": None,
    "raw_dir": None,
    "output_dir": None,
    "raw": {
        # Daily export files, e.g. M10_D06_tile1-1.tif, M09_D23_tile0-0_part2.tif, or M10_D16_part1.tif (a day
        # recorded as one tile, often an approach day). Groups: month, day, optional row and col, optional part
        # (default 1); a name without row/col takes its tile from its slice labels.
        "file_pattern": r"^M(?P<month>\d{2})_D(?P<day>\d{2})(?:_tile(?P<row>\d+)-(?P<col>\d+))?(?:_part(?P<part>\d+))?\.tif$",
        # Per-slice ImageJ labels, e.g. G460-0186_26-10-06_000146_0-1-1_InLens_raw.tif
        "label_pattern": r"^(?P<instrument>.+?)_(?P<date>\d{2}-\d{2}-\d{2})_(?P<time>\d{6})_(?P<group>\d+)-(?P<row>\d+)-(?P<col>\d+)_(?P<detector>[^_]+)(?:_raw)?\.tif$",
        # Applied to f"{date}_{time}" from the label pattern
        "label_time_format": "%y-%m-%d_%H%M%S",
        "recursive": True,
    },
    # Restricts every step after check. Keys: start, end (timestamps), z_start, z_end (inclusive).
    "selection": {},
    # What the `em-pipe` command found in the raw files' headers: slices, tiles (the most in one slice), tile_px
    # ([height, width] of the largest tile), tile_images, raw_gpx (raw pixels, 10^9), canvas_mpx. Used by slurm.auto.
    "detected": {},
    # Slurm settings per job for run_pipeline.sh: array (number of tasks), cpus, mem, time (a quoted
    # string, e.g. "04:00:00"), partition, gres. Unset keys keep the #SBATCH defaults of slurm/<step>.sbatch (partition: SBATCH_PARTITION
    # from slurm/site.sh, else the cluster's default).
    # Jobs: check, preview, preview_merge, refmask, refmask_merge, stitch, stitch_merge, align, align_solve,
    # shading, overlaps, overlaps_merge, patchgrid, layoutrel, zrelations, zrelations_merge, patchsolve,
    # patchsolve_solve, refstats, refstats_merge, intensity,
    # render_init, render, pyramid (one job per scale), export.
    "slurm": {
        "mail_user": None,          # sbatch --mail-user (failure mails); null: Slurm's default
        # true: every job's array size, cpus, mem and time from the dataset's size (the detected: section;
        # pipeline/resources.py). A job's keys set in the config still win, key by key
        "auto": False,
        "preview": {"array": 20},
        "refmask": {"array": 10},
        "refstats": {"array": 10},
        "stitch": {"array": 10},
        "align": {"array": 20},
        "overlaps": {"array": 20},
        "zrelations": {"array": 10},
        "render_init": {"mem": "16G"},   # render.sbatch's 160G is sized for render run
        "render": {"array": 20},
        "pyramid": {"array": 10},
    },
}

# Step modules, in pipeline order; each has a DEFAULTS section of the same name.
STEPS = ("check", "preview", "refmask", "stitch", "align", "shading", "overlaps", "patchgrid", "layoutrel", "kfshading",
         "zrelations", "patchsolve", "refstats", "intensity",
         "destreak",
         "render", "pyramid", "export", "precomputed", "upload", "serve", "movie")
# run_pipeline.sh's steps, in its order (quality: tools/slice_quality.py; summary: tools/qc_summary.py)
STEPS_IN_ORDER = ("check", "preview", "refmask", "stitch", "align", "shading", "overlaps", "patchgrid", "layoutrel",
                  "zrelations", "patchsolve", "refstats", "intensity", "render", "pyramid", "export", "quality",
                  "summary", "precomputed", "upload")
JOBS = ("check", "preview", "preview_merge", "refmask", "refmask_merge", "stitch", "stitch_merge", "align",
        "align_solve", "shading", "overlaps", "overlaps_merge", "patchgrid", "layoutrel", "zrelations",
        "zrelations_merge", "patchsolve", "patchsolve_solve", "refstats",
        "refstats_merge", "intensity",
        "render_init", "render", "pyramid", "export", "slice_quality",
        "slice_quality_merge", "qc_summary", "precomputed_init",
        "precomputed", "precomputed_verify", "upload", "upload_finish")
ARRAY_JOBS = ("preview", "refmask", "stitch", "align", "overlaps", "zrelations", "patchsolve", "refstats", "render",
              "pyramid", "slice_quality", "precomputed", "upload")
# Steps that are no longer part of the pipeline: when each was removed and the folder it is kept in, with its
# tests. Configs written before then still name them: pipeline/preflight.py accepts a section that only says
# enabled: false and the Slurm entries of the step's jobs (neither has an effect), and refuses anything else.
REMOVED_STEPS = {"zcorrect": ("26 Nov 2026", "dev/2026-11_zstep_correction/zcorrect_step")}
REMOVED_JOBS = {"zcorrect": "zcorrect", "zcorrect_solve": "zcorrect"}   # job: its step
SLURM_KEYS = ("mail_user", "auto")   # keys of the slurm: section that are not jobs
_SBATCH = {"cpus": "--cpus-per-task", "mem": "--mem", "time": "--time", "partition": "--partition",
           "gres": "--gres"}


def removed_note(step):
    """A clause for messages: that ``step`` is no longer part of the pipeline, since when, and where it is kept."""
    when, where = REMOVED_STEPS[step]
    return f"the {step} step was removed from the pipeline on {when} (it is kept in {where})"


def deep_merge(base, override):
    """Return a copy of ``base`` with ``override`` merged in recursively."""
    out = copy.deepcopy(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def _read_user(path, seen=()):
    """A config file's settings; ``base: other.yaml`` (relative to the file) is read first and the
    file's own settings are merged over it, so a variant lists only what it changes."""
    path = Path(path).resolve()
    if path in seen:
        raise ValueError(f"config {path}: 'base' chain loops back to itself")
    with open(path) as fh:
        user = yaml.safe_load(fh) or {}
    base = user.pop("base", None)
    if base:
        user = deep_merge(_read_user(path.parent / base, (*seen, path)), user)
    return user


def load_config(path, raw_dir=None, output_dir=None, step_defaults=None):
    """Load a dataset config, apply defaults and command-line path overrides.

    step_defaults: {section_name: defaults_dict} for the step(s) being run.
    """
    user = _read_user(path)
    # Every step's section with its defaults, whichever step is running: a step that asks another step's
    # setting (is the flat-field on? is decurtaining?) then gets that step's default, not a guess of its own.
    defaults = deep_merge(deep_merge(DEFAULTS, _all_step_defaults()), step_defaults or {})
    cfg = deep_merge(defaults, user)
    if raw_dir:
        cfg["raw_dir"] = raw_dir
    if output_dir:
        cfg["output_dir"] = output_dir
    for key in ("raw_dir", "output_dir"):
        if not cfg.get(key):
            raise ValueError(f"config {path}: '{key}' is not set")
        cfg[key] = str(Path(cfg[key]).expanduser())
    cfg["config_path"] = str(Path(path).resolve())
    return cfg


# output_dir holds only what people look at: the volume (<name>.ome.zarr), a quick-look TIFF and
# qc/ (check report and plots). Every step's working state and the logs live under work/.

def step_path(cfg, step, *parts):
    """``output_dir/work/<step>/<parts...>`` (nothing created: for reading other steps' outputs)."""
    return Path(cfg["output_dir"]).joinpath("work", step, *parts)


def step_dir(cfg, step, *parts):
    """``step_path``, creating the step's folder."""
    d = step_path(cfg, step)
    d.mkdir(parents=True, exist_ok=True)
    return d.joinpath(*parts) if parts else d


def qc_path(cfg, name):
    """``output_dir/qc/<name>``: reports and plots for people, one flat folder."""
    d = Path(cfg["output_dir"]) / "qc"
    d.mkdir(parents=True, exist_ok=True)
    return d / name


def get(cfg, dotted, default=None):
    """Look up a dotted key such as 'slurm.render.mem'."""
    node = cfg
    for part in dotted.split("."):
        if not isinstance(node, dict) or part not in node:
            return default
        node = node[part]
    return node


_ALL = None


def _all_step_defaults():
    global _ALL
    if _ALL is None:
        _ALL = step_defaults()
    return _ALL


def step_defaults(*sections):
    """Merged DEFAULTS of the step modules owning ``sections`` (every step if none are given)."""
    out = {}
    for step in sections or STEPS:
        if step in STEPS:
            out = deep_merge(out, importlib.import_module(f"pipeline.{step}").DEFAULTS)
    return out


def job_options(cfg, job):
    """One job's Slurm settings (array, cpus, mem, time, partition, gres). With slurm.auto the values sized
    from the dataset (pipeline/resources.py), overridden key by key by what the config file itself sets for
    the job; else the config's values over config.py's defaults."""
    if job not in JOBS:
        raise ValueError(f"unknown job {job!r}; expected one of {JOBS}")
    slurm = cfg.get("slurm") or {}
    opts = slurm.get(job) or {}
    if not isinstance(opts, dict):
        raise ValueError(f"slurm.{job} must be a group of settings ({', '.join(('array', *_SBATCH))})")
    if slurm.get("auto"):
        from . import resources
        # what the config file itself sets (cfg's slurm section also holds config.py's defaults)
        user = (_read_user(cfg["config_path"]).get("slurm") or {}) if cfg.get("config_path") else slurm
        mine = user.get(job) if isinstance(user.get(job), dict) else {}
        opts = {**resources.auto(cfg).get(job, {}), **mine}
    unknown = set(opts) - {"array", *_SBATCH}
    if unknown:
        raise ValueError(f"slurm.{job}: unknown keys {sorted(unknown)}")
    if not isinstance(opts.get("time", ""), str):
        # YAML reads an unquoted 04:00:00 as the integer 14400, which Slurm would take as minutes.
        raise ValueError(f"slurm.{job}.time must be a quoted string such as \"04:00:00\"")
    return dict(opts)


def sbatch_args(cfg, job):
    """sbatch options (job name aside) for one run_pipeline.sh job from the config's ``slurm`` section."""
    opts = job_options(cfg, job)
    slurm = cfg.get("slurm") or {}
    array = job in ARRAY_JOBS
    args = [f"--output={Path(cfg['output_dir']) / 'work' / 'logs' / ('%x-%A_%a.out' if array else '%x-%j.out')}"]
    if array:
        args.append(f"--array=0-{int(opts.get('array', 1)) - 1}")
    args += [f"{flag}={opts[key]}" for key, flag in _SBATCH.items() if opts.get(key) is not None]
    if slurm.get("mail_user"):
        args.append(f"--mail-user={slurm['mail_user']}")
    return args


def merged(path):
    """The config at ``path`` over every default of every section (steps and the movie tools), without the
    file's own location: what the steps read."""
    from . import preflight
    tree = preflight.known_tree()
    cfg = load_config(path, step_defaults={k: v for k, v in tree.items() if k not in DEFAULTS})
    cfg.pop("config_path", None)
    return cfg


def _main(argv=None):
    """Config values and sbatch options for run_pipeline.sh (two calls cover a whole submission).

    python -m pipeline.config --config C --get output_dir upload.enabled
        one value per line, step defaults included; JSON for non-strings (e.g. true, 7)
    python -m pipeline.config --config C --sbatch-args [JOB ...]
        one line per job (default: every job): the job, then its sbatch options, tab-separated
    python -m pipeline.config --config C --dump
        the merged config (file over every default) as JSON with sorted keys
    python -m pipeline.config --config C --validate
        the checks run before anything is submitted (pipeline/preflight.py); exit code 1 on errors
    """
    p = argparse.ArgumentParser(description=_main.__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True)
    what = p.add_mutually_exclusive_group(required=True)
    what.add_argument("--validate", action="store_true",
                      help="check the config before a run (pipeline/preflight.py): unknown keys, settings that do "
                           "not work together, raw_dir, EsB files; exit code 1 on errors")
    what.add_argument("--get", nargs="+", metavar="KEY", help="dotted keys, e.g. upload.enabled")
    what.add_argument("--sbatch-args", nargs="*", metavar="JOB", choices=JOBS, help=f"jobs: {', '.join(JOBS)}")
    what.add_argument("--dump", action="store_true",
                      help="the config as every step sees it: the file (after its base chain) over every default, as "
                           "JSON with sorted keys; for comparing what a config resolves to before and after a change")
    p.add_argument("--default", default="", help="--get: printed for keys that are not set")
    a = p.parse_args(argv)
    if a.validate:
        from . import preflight
        return preflight.main([a.config])
    if a.dump:
        print(json.dumps(merged(a.config), indent=1, sort_keys=True, default=str))
        return 0
    if a.sbatch_args is not None:
        cfg = load_config(a.config)
        for job in a.sbatch_args or JOBS:
            print("\t".join([job, *sbatch_args(cfg, job)]))
        return 0
    cfg = load_config(a.config, step_defaults=step_defaults(*{key.split(".")[0] for key in a.get}))
    for key in a.get:
        value = get(cfg, key, a.default)
        print("" if value is None else value if isinstance(value, str) else json.dumps(value))
    return 0


if __name__ == "__main__":
    sys.exit(_main())
