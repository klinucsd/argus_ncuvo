"""CDeep3M segmentation of microscopy images, for agents.

One function per task. Each prints a short Markdown report that starts with the settings it used,
so an answer can show exactly how a result was produced, and returns a dict for further work.

    import cdeep3m_lib as cd
    cd.environment()                                   # hardware, folders, time estimates
    cd.settings()                                      # every setting, its value and meaning
    cd.set_defaults(updates=5000)                      # change a default for this project
    cd.models(target="mitochondria")                   # the CDeep3M model zoo and own models
    cd.suggest_models(11923, target="mitochondria")    # which model fits these data (CIL record or folder)
    cd.predict("images/", model="sbem-mitochondria")   # segment; model by name or CIL ID (50689)
    cd.predict(11923, model=50681)                     # images straight from a Cell Image Library record
    cd.prepare_images("https://.../volume.mrc", model=50692)   # shrink/enhance for the model; long: plan, start=True
    cd.prepare_status("volume_shrink5_enh"); cd.predict("volume_shrink5_enh", model=50692)   # long: plan
    cd.predict("volume_shrink5_enh", model=50692, start=True)   # background, in blocks, one per GPU
    cd.prediction_status("50692_volume_shrink5_enh"); cd.stop_prediction(...)
    cd.prepare_training("train/images", "train/labels", name="mito")
    cd.train("sbem-mitochondria", "mito", name="mito-ft")             # shows the plan only
    cd.train("sbem-mitochondria", "mito", name="mito-ft", start=True) # starts in the background
    cd.training_status("mito-ft"); cd.stop_training("mito-ft")
    cd.finish_training("mito-ft")                      # -> a model usable by predict()
    cd.evaluate("<prediction name>", "labels/"); cd.show("<prediction name>", labels="labels/")
    cd.compare(["<prediction 1>", "<prediction 2>"], "labels/")   # side by side, per-image changes

Built on CDeep3M-anywhere (CRBS/NCMIR): CDeep3M2's pipeline, ncnn prediction, PyTorch trainer.
"""
import csv
import glob
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tarfile
import time
import urllib.request

import numpy as np

LIB_VERSION = 14
CDEEP3M2 = os.environ.get("CDEEP3M2", "/opt/cdeep3m2")
ANYWHERE = os.environ.get("CDEEP3M_ANYWHERE", "/opt/cdeep3m-anywhere")
FRAMES = ("1fm", "3fm", "5fm")
IMAGE_EXT = (".png", ".tif", ".tiff")


def _one_vulkan_icd():
    """Use one NVIDIA Vulkan driver file. The image ships /usr/share/vulkan/icd.d/nvidia_icd.json for GPU
    setups that do not mount one; newer ones also mount /etc/vulkan/icd.d/nvidia_icd.json, and with both,
    Vulkan lists every GPU twice (one block worker per GPU would then put two on one card). Inherited by
    every process started from here."""
    if os.environ.get("VK_ICD_FILENAMES") or os.environ.get("VK_DRIVER_FILES"):
        return
    mounted, shipped = "/etc/vulkan/icd.d/nvidia_icd.json", "/usr/share/vulkan/icd.d/nvidia_icd.json"
    if os.path.isfile(mounted) and os.path.isfile(shipped):
        os.environ["VK_ICD_FILENAMES"] = os.environ["VK_DRIVER_FILES"] = mounted


_one_vulkan_icd()

# Pretrained models: the CDeep3M model zoo (https://cdeep3m.crbs.ucsd.edu/home/pre_trained_models), as a
# catalog shipped with this skill (cdeep3m_models.json, built by tools/build_model_catalog.py). Each
# model is known by a short name and by its CIL model ID.
def _load_zoo():
    try:
        doc = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "cdeep3m_models.json")))
        return {m["name"]: m for m in doc["models"]}
    except (OSError, ValueError, KeyError):
        return {"sbem-mitochondria": {
            "id": 50681, "name": "sbem-mitochondria", "title": "SBEM and ssTEM Mitochondria", "target": "mitochondria",
            "about": "Mitochondria in serial block-face SEM and serial-section TEM images", "imaging": "SBEM, TEM",
            "pixel_nm": 4.8, "slice_nm": 70, "doi": "10.7295/W9CDEEP3M50681", "bytes": 684759040,
            "url": "https://cildata.crbs.ucsd.edu/media/model_display/50681/SBEM_Mitochondria.tar",
            "networks": ["1fm", "3fm", "5fm"], "test_entry": False}}


ZOO = _load_zoo()


def _model_key(x):
    """A model's name from its name, its CIL model ID (50689, "50689", "CIL_50689") or an earlier result."""
    if isinstance(x, dict):
        x = x.get("model") or x.get("name")
    if x is None:
        return None
    m = re.fullmatch(r"\s*(?:CIL[_: ]?|CDEEP3M)?(\d+)\s*", str(x), re.IGNORECASE)
    if m:
        for k, z in ZOO.items():
            if z.get("id") == int(m.group(1)):
                return k
        raise ValueError("no model with CIL ID %s in the model zoo; models() lists them" % m.group(1))
    return str(x)


# Every setting: default and meaning. Functions take any of them as keyword arguments;
# set_defaults() changes them for the whole project.
SETTINGS = {
    "frames": ("1fm", "Networks to use: 1fm (one slice), 3fm, 5fm (3 or 5 neighbouring slices), or a "
                      "combination such as 1fm,3fm,5fm, whose predictions are averaged (more accurate, slower)"),
    "augspeed": (1, "Prediction: how many flipped and rotated copies of each image are predicted and averaged. "
                    "1 = all (best quality), 2, 4, 10 = one copy (fastest)"),
    "device": ("auto", "auto (the GPU when there is one), gpu or cpu"),
    "precision": ("auto", "Prediction on the CPU: auto (int8 when the model has an int8 version), fp32 or int8"),
    "threshold": (0.5, "Probability above which a pixel counts as the object, for masks and scores: 0 to 1, "
                       "or on CDeep3M's 0-255 image scale (128 = 0.5)"),
    "updates": (3000, "Training: number of updates"),
    "learning_rate": (0.001, "Training: starting learning rate (0.001 for fine-tuning a model; "
                             "0.01 when training from scratch)"),
    "iter_size": (2, "Training: batches accumulated per update (memory stays the same; time grows with it)"),
    "batch": (5, "Training: image patches per batch"),
    "threads": (None, "CPU threads; empty = the CPUs this pod actually has"),
    "checkpoint_every": (100, "Training: save a checkpoint every this many updates (it also saves every 10 minutes)"),
}


# ----------------------------------------------------------------------------- folders and settings
def _sage_output():
    """ARGUS's output folder for this notebook (a variable in the notebook kernel), or None."""
    v = os.environ.get("SAGE_OUTPUT_DIR")
    if not v:
        try:
            from IPython import get_ipython
            ip = get_ipython()
            v = ip.user_ns.get("SAGE_OUTPUT_DIR") if ip else None
        except Exception:
            v = None
    return v if v and os.path.isdir(v) else None


def _workspace():
    """The project folder. Under ARGUS it sits next to the notebook, not in ARGUS's output folder,
    whose files ARGUS clears when a cell is rerun: models and training runs must survive that."""
    w = os.environ.get("CDEEP3M_WORK")
    if not w:
        out = _sage_output()
        w = os.path.join(os.path.dirname(out.rstrip("/")) if out else os.getcwd(), "cdeep3m")
    os.makedirs(w, exist_ok=True)
    return w


def _for_display(path):
    """A copy of a figure in ARGUS's output folder, where answers can embed it (the original stays in
    the project folder)."""
    out = _sage_output()
    if not out:
        return path
    dest = os.path.join(out, os.path.basename(os.path.dirname(path)) + "_" + os.path.basename(path))
    shutil.copy(path, dest)
    return dest


def _scratch():
    s = os.environ.get("CDEEP3M_SCRATCH", "/tmp/cdeep3m")
    os.makedirs(s, exist_ok=True)
    return s


def _models_dir():
    """The project's own trained models (small, kept)."""
    m = os.environ.get("CDEEP3M_MODELS") or os.path.join(_workspace(), "models")
    os.makedirs(m, exist_ok=True)
    return m


def _zoo_dir():
    """Downloaded pretrained models: large and re-downloadable in seconds, so kept in the temporary
    folder rather than on the project's (often small) persistent storage."""
    z = os.path.join(_scratch(), "pretrained")
    os.makedirs(z, exist_ok=True)
    return z


def _model_path(name):
    return os.path.join(_zoo_dir() if name in ZOO else _models_dir(), name)


def _free_gb(path):
    while path and not os.path.exists(path) and os.path.dirname(path) != path:    # a folder not made yet
        path = os.path.dirname(path)
    try:
        st = os.statvfs(path)
        return st.f_bavail * st.f_frsize / 1e9
    except OSError:
        return float("nan")


def _settings_file():
    return os.path.join(_workspace(), "settings.json")


def _saved():
    try:
        return json.load(open(_settings_file()))
    except (OSError, ValueError):
        return {}


def _effective(overrides):
    bad = [k for k in overrides if k not in SETTINGS]
    if bad:
        raise ValueError("unknown setting(s) %s; known: %s" % (", ".join(bad), ", ".join(SETTINGS)))
    s = {k: v[0] for k, v in SETTINGS.items()}
    s.update(_saved())
    s.update({k: v for k, v in overrides.items() if v is not None})
    if s["threads"] in (None, "", 0):
        s["threads"] = cpu_count()
    s["frames"] = _frames(s["frames"])
    t = float(s["threshold"])
    if not 0 <= t <= 255:
        raise ValueError("threshold must be 0 to 1, or 0 to 255 on the image scale")
    s["threshold"] = round(t / 255, 4) if t > 1 else t
    if int(s["augspeed"]) not in (1, 2, 4, 10):
        raise ValueError("augspeed must be 1, 2, 4 or 10")
    if s["device"] not in ("auto", "gpu", "cpu"):
        raise ValueError("device must be auto, gpu or cpu")
    return s


def _frames(f):
    fl = [x.strip() for x in (f.split(",") if isinstance(f, str) else f) if x.strip()]
    bad = [x for x in fl if x not in FRAMES]
    if bad or not fl:
        raise ValueError("frames must be from 1fm, 3fm, 5fm (got %s)" % f)
    return [x for x in FRAMES if x in fl]


def _settings_table(s, keys):
    rows = ["| Setting | Value |", "|---|---|"]
    for k in keys:
        v = s[k]
        rows.append("| %s | %s |" % (k, ", ".join(v) if isinstance(v, list) else v))
    return "\n".join(rows)


def settings():
    """Print every setting with its current value, default and meaning."""
    saved = _saved()
    s = _effective({})
    print("## Settings\n")
    print("Any setting can be changed for a single run, or saved as this project's default.\n")
    print("| Setting | Current | Default | Meaning |")
    print("|---|---|---|---|")
    for k, (d, doc) in SETTINGS.items():
        cur = s[k]
        cur = ", ".join(cur) if isinstance(cur, list) else cur
        mark = " (project)" if k in saved else ""
        print("| %s | %s%s | %s | %s |" % (k, cur, mark, "—" if d is None else d, doc))
    print("\nProject settings file: `%s`" % _settings_file())
    return s


def set_defaults(**kw):
    """Change settings for this project (saved in the project folder). Pass None to restore a default."""
    _effective({k: v for k, v in kw.items() if v is not None})          # validate
    saved = _saved()
    for k, v in kw.items():
        if v is None:
            saved.pop(k, None)
        else:
            saved[k] = v
    json.dump(saved, open(_settings_file(), "w"), indent=1)
    print("Saved for this project: " + (", ".join("%s = %s" % kv for kv in saved.items()) or "nothing (all defaults)"))
    return saved


# ----------------------------------------------------------------------------- hardware
def cpu_count():
    """CPUs this container may use (its CPU limit, not the machine's core count)."""
    n = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    try:
        q, p = open("/sys/fs/cgroup/cpu.max").read().split()
        if q != "max":
            n = min(n, max(1, int(int(q) / int(p))))
    except (OSError, ValueError):
        pass
    return n


def _gpu():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=20).stdout.strip()
        return out.splitlines()[0] if out else None
    except (OSError, subprocess.SubprocessError):
        return None


def _seconds_per_update(s, gpu):
    # Measured: 0.2 s per batch on an RTX 2080 Ti; ~3.2 s per batch on 8 CPU threads (fewer threads are
    # slower in proportion; more than 8 were not measured, so no further gain is assumed).
    per_batch = 0.2 if (gpu and s["device"] != "cpu") else 3.2 * 8 / min(8, max(1, int(s["threads"])))
    return per_batch * int(s["iter_size"]) * int(s["batch"]) / 5


def _fmt_time(sec):
    sec = int(sec)
    if sec < 90:
        return "%d s" % sec
    if sec < 5400:
        return "%d min" % round(sec / 60)
    return "%.1f h" % (sec / 3600)


def environment():
    """Report the hardware, the folders used and rough time estimates."""
    gpu = _gpu()
    s = _effective({})
    try:
        import torch
        cuda = torch.cuda.is_available()
        tv = torch.__version__
    except Exception:
        cuda, tv = False, "not installed"
    print("## Environment\n")
    print("| | |\n|---|---|")
    print("| GPU | %s |" % (gpu or "none"))
    print("| PyTorch | %s, GPU training %s |" % (tv, "available" if cuda else "not available"))
    print("| CPUs available | %d |" % cpu_count())
    print("| Project folder (kept): own models, predictions, settings | `%s`, %.1f GB free |" % (_workspace(), _free_gb(_workspace())))
    print("| Temporary folder: pretrained models, training data, training runs | `%s`, %.1f GB free, not kept when the pod stops |"
          % (_scratch(), _free_gb(_scratch())))
    spu = _seconds_per_update(s, gpu if cuda else None)
    print("\nTraining with the current settings: about %.1f s per update, so %d updates take about %s. "
          "Estimates from measured runs; the first updates show the real speed."
          % (spu, s["updates"], _fmt_time(spu * s["updates"])))
    return {"gpu": gpu, "cuda": cuda, "cpus": cpu_count(), "workspace": _workspace()}


# ----------------------------------------------------------------------------- data helpers
def sample_data():
    """Paths of the sample dataset shipped with CDeep3M2 (SBEM mitochondria, 1024x1024 slices)."""
    root = os.path.join(CDEEP3M2, "mito_testsample")
    d = {"training_images": root + "/training/images", "training_labels": root + "/training/labels",
         "validation_images": root + "/validation/images", "validation_labels": root + "/validation/labels",
         "test_images": root + "/testset"}
    print("## Sample data (SBEM mitochondria)\n")
    print("| Set | Folder | Images |\n|---|---|---|")
    for k, v in d.items():
        print("| %s | `%s` | %d |" % (k.replace("_", " "), v, len(_images(v))))
    return d


def _images(folder):
    if os.path.isfile(folder):
        return [folder]
    return sorted(f for f in glob.glob(os.path.join(folder, "*")) if f.lower().endswith(IMAGE_EXT))


def _check_folder(folder, what):
    files = _images(folder)
    if not files:
        raise FileNotFoundError("no images (.png/.tif) found for %s: %s" % (what, folder))
    return files


def _run(cmd, log, cwd=None, env=None):
    with open(log, "a") as f:
        f.write("\n$ %s\n" % " ".join(map(str, cmd)))
        f.flush()
        r = subprocess.run(list(map(str, cmd)), cwd=cwd, env=env, stdout=f, stderr=subprocess.STDOUT)
    return r.returncode


def _tail(path, n=15):
    try:
        return "".join(open(path, errors="replace").readlines()[-n:])
    except OSError:
        return ""


# ----------------------------------------------------------------------------- models
def _mb(n):
    return "%.0f MB" % (n / 1e6) if n else "?"


def _targets(z, target):
    """True when a model segments the target; matched on the word's first letters, so "mitochondrion",
    "mitochondria", "membrane" and "membranes" all match."""
    if not target:
        return True
    return any(w[:6] in z["target"] for w in re.findall(r"[a-z]+", str(target).lower()) if len(w) > 2)


def models(target=None, imaging=None, include_tests=False):
    """List the pretrained models of the CDeep3M model zoo (optionally only those for a target such as
    "mitochondria" or "membranes", or an imaging method such as "SBEM") and the project's own models."""
    zoo = [z for z in ZOO.values() if (include_tests or not z.get("test_entry"))
           and _targets(z, target)
           and (not imaging or str(imaging).lower() in z["imaging"].lower())]
    print("## Models\n")
    print("Pretrained models from the CDeep3M model zoo, by name or CIL model ID. Each was trained on images "
          "of one pixel size; images at a similar size segment best.\n")
    print("| Model | CIL ID | Segments | Imaging | Pixel size (X/Y, Z) | Networks | Size | Downloaded |")
    print("|---|---|---|---|---|---|---|---|")
    for z in zoo:
        px = "%g nm, %s" % (z["pixel_nm"], "%g nm" % z["slice_nm"] if z.get("slice_nm") else "Z not stated") \
            if z.get("pixel_nm") else "not stated"
        if z.get("input"):
            px = "works at %g nm%s (zoo page: %s)" % (z["input"]["pixel_nm"], ", enhanced" if z["input"].get("enhance") else "", px)
        here = os.path.isdir(os.path.join(_zoo_dir(), z["name"], "1fm"))
        print("| %s | %s | %s | %s | %s | %s | %s | %s |" % (
            z["name"], z["id"], z["about"], z["imaging"], px, ", ".join(z.get("networks") or []) or "?",
            _mb(z.get("bytes")), "yes" if here else "no (on first use)"))
    own = []
    for d in sorted(glob.glob(os.path.join(_models_dir(), "*"))):
        name = os.path.basename(d)
        if name in ZOO or not os.path.isdir(d):
            continue
        info = {}
        try:
            info = json.load(open(os.path.join(d, "source.json")))
        except (OSError, ValueError):
            pass
        own.append(name)
        if len(own) == 1:
            print("\n**Trained in this project**\n\n| Model | Trained from | Updates | Networks | Folder |\n|---|---|---|---|---|")
        frames = [f for f in FRAMES if os.path.isdir(os.path.join(d, f))]
        print("| %s | %s | %s | %s | `%s` |" % (name, info.get("base_model", "?"), info.get("updates", "?"),
                                               ", ".join(frames), d))
    print("\nCite the model zoo as: Haberl et al., Nat Methods 15, 677-680 (2018), doi:10.1038/s41592-018-0106-z.")
    return {"pretrained": [z["name"] for z in zoo], "own": own}


_IMAGING = {"SBEM": ("scanning electron", "sem", "block", "sbem", "sbf", "3view"), "TEM": ("transmission electron", "tem", "electron; film"),
            "electron tomography": ("tomograph",)}


def _model_px(z):
    """The pixel size a model works at: measured in use when known, else the zoo page's."""
    return (z.get("input") or {}).get("pixel_nm") or z.get("pixel_nm")


def _fit(z, pixel_nm=None, imaging=None):
    """How well a pretrained model suits data of this pixel size and imaging: (rating, note)."""
    notes, rating = [], "unknown"
    mp, inp = _model_px(z), z.get("input") or {}
    if pixel_nm and mp:
        r = float(pixel_nm) / mp
        rating = "good" if 1 / 1.5 <= r <= 1.5 else "fair" if 1 / 2.5 <= r <= 2.5 else "poor"
        notes.append("pixels %g nm vs the model's %g nm (%s)" % (
            pixel_nm, mp, "similar" if rating == "good" else
            "the images are %.1f× %s" % (max(r, 1 / r), "coarser" if r > 1 else "finer")))
        if r < 1 / 1.5:
            notes.append("prepare the images with shrink %g to reach it" % round(1 / r, 1))
    elif mp:
        notes.append("pixel size of the images not known; the model's is %g nm" % mp)
    if inp.get("note"):
        notes.append(inp["note"])
    if inp.get("enhance"):
        notes.append("prepare with enhance")
    if imaging:
        im = imaging.lower()
        keys = [k for k, words in _IMAGING.items() if any(w in im for w in words)]
        if keys:
            same = any(k.lower() in z["imaging"].lower() for k in keys)
            notes.append("imaging %s the model's (%s)" % ("matches" if same else "differs from", z["imaging"]))
            if not same and rating == "good":
                rating = "fair"
        elif "electron" in im:
            notes.append("electron microscopy, type not stated")
        else:
            notes.append("not electron microscopy (the models are trained on EM)")
            rating = "poor"
    return rating, "; ".join(notes)


def _data_info(images):
    """(pixel_nm, imaging, label) of the data: from a CIL record's catalog entry, else unknown."""
    pm = _prepared_meta(images)
    if pm:
        return pm.get("pixel_nm"), None, "prepared images %s" % pm["name"]
    if isinstance(images, dict) and images.get("folder"):          # what cil.slices() returned
        if images.get("id") is not None:
            return (images.get("pixel_nm") or [None])[0], images.get("imaging"), "CIL_%s" % images["id"]
        return None, None, images["folder"]
    if _is_cil(images):
        try:
            r = _cil()._record_or_fail(images)
            return r.get("pixel_nm_x"), r.get("imaging_mode"), "CIL_%d" % r["id"]
        except LookupError:
            return None, None, str(images)
    return None, None, str(images)


def suggest_models(images=None, target=None, pixel_nm=None, imaging=None):
    """Rank the pretrained models for some data: a CIL record ID (its pixel size and imaging are read from
    the catalog) or a folder, with pixel_nm and imaging given when known. target: e.g. "mitochondria"."""
    px, im, label = _data_info(images) if images is not None else (None, None, "the images")
    px, im = pixel_nm or px, imaging or im
    zoo = [z for z in ZOO.values() if not z.get("test_entry")
           and _targets(z, target)]
    order = {"good": 0, "fair": 1, "unknown": 2, "poor": 3}
    ranked = sorted(((z,) + _fit(z, px, im) for z in zoo),
                    key=lambda t: (order[t[1]], abs((px or _model_px(t[0]) or 1) - (_model_px(t[0]) or 0))))
    print("## Models for %s\n" % label)
    print("Data: pixel size %s, imaging %s%s.\n" % ("%g nm" % px if px else "not known", im or "not stated",
                                                    ", as recorded in the CIL catalog" if _is_cil(images) else ""))
    print("| Model | CIL ID | Segments | Fit | Why |\n|---|---|---|---|---|")
    for z, rating, note in ranked:
        print("| %s | %s | %s | %s | %s |" % (z["name"], z["id"], z["about"], rating, note))
    print("\nCDeep3M models work best on images at the pixel size they were trained on; a poor fit can "
          "still be tested on a few images and scored, or improved by fine-tuning.")
    return {"data": label, "pixel_nm": px, "imaging": im,
            "models": [{"model": z["name"], "id": z["id"], "fit": r, "why": n} for z, r, n in ranked]}


def _is_cil(x):
    if isinstance(x, dict):
        return "id" in x and "folder" not in x
    if isinstance(x, int):
        return True
    return isinstance(x, str) and not os.path.exists(x) and bool(re.fullmatch(r"\s*(?:CIL[_: ]?)?\d+\s*", x, re.I))


def _cil():
    """The cil skill's library (the Cell Image Library), installed next to this skill."""
    try:
        import cil_lib
    except ImportError:
        here = os.path.dirname(os.path.abspath(__file__))
        for d in (os.path.join(os.path.dirname(here), "cil"), os.path.expanduser("~/.deepagents/agent/skills/cil")):
            if os.path.isfile(os.path.join(d, "cil_lib.py")) and d not in sys.path:
                sys.path.insert(0, d)
        import cil_lib
    return cil_lib


def _caffemodel(frame_dir):
    cands = glob.glob(os.path.join(frame_dir, "trainedmodel", "*.caffemodel"))
    if not cands:
        raise FileNotFoundError("no .caffemodel in %s/trainedmodel" % frame_dir)
    num = lambda p: int((re.findall(r"(\d+)", os.path.basename(p)) or ["0"])[-1])
    return sorted(cands, key=num)[-1]


def get_model(name, frames=None, calibration_images=None):
    """Make a model ready for prediction: download a pretrained one if needed, convert to ncnn.
    calibration_images: a folder of training images to also build an int8 version (faster on the CPU)."""
    name = _model_key(name)
    d = _model_path(name)
    fl = _frames(frames or "1fm")
    log = os.path.join(_scratch(), "get_model.log")
    if name in ZOO and ZOO[name].get("networks"):
        missing = [f for f in fl if f not in ZOO[name]["networks"]]
        if missing:
            raise ValueError("model %s has only the %s network(s), not %s" % (
                name, ", ".join(ZOO[name]["networks"]), ", ".join(missing)))
    if not os.path.isfile(os.path.join(d, "1fm", "deploy.prototxt")):
        if name not in ZOO:
            raise FileNotFoundError("unknown model %r; models() lists the pretrained and own models" % name)
        z = ZOO[name]
        tmp = os.path.join(_scratch(), "download_" + name)
        shutil.rmtree(tmp, ignore_errors=True)
        os.makedirs(tmp)
        print("Downloading %s (CIL %s, %s) from the CDeep3M model zoo ..." % (z["title"], z["id"], _mb(z.get("bytes"))),
              flush=True)
        t0 = time.time()
        urllib.request.urlretrieve(z["url"], os.path.join(tmp, "model.tar"))
        with tarfile.open(os.path.join(tmp, "model.tar")) as t:
            t.extractall(tmp, filter="data")
        hits = glob.glob(os.path.join(tmp, "**", "1fm", "deploy.prototxt"), recursive=True)
        if not hits:
            raise RuntimeError("the downloaded archive has no 1fm/deploy.prototxt")
        shutil.rmtree(d, ignore_errors=True)
        shutil.move(os.path.dirname(os.path.dirname(hits[0])), d)
        shutil.rmtree(tmp, ignore_errors=True)
        json.dump({"source": "model zoo", "id": z["id"], "title": z["title"], "doi": z["doi"], "url": z["url"]},
                  open(os.path.join(d, "source.json"), "w"), indent=1)
        print("Downloaded in %s." % _fmt_time(time.time() - t0), flush=True)
    done = []
    for f in fl:
        fd = os.path.join(d, f)
        if not os.path.isdir(fd):
            raise FileNotFoundError("model %s has no %s network" % (name, f))
        need32 = not os.path.isfile(os.path.join(fd, "ncnn", "model.param"))
        need8 = calibration_images and not os.path.isfile(os.path.join(fd, "ncnn", "int8", "model.param"))
        if not (need32 or need8):
            continue
        cmd = [ANYWHERE + "/ncnn/convert_model.sh", os.path.join(fd, "deploy.prototxt"), _caffemodel(fd),
               os.path.join(fd, "ncnn")]
        if need8:
            cal = os.path.join(_scratch(), "calib_%s_%s" % (name, f))
            shutil.rmtree(cal, ignore_errors=True)
            if _run(["python3", ANYWHERE + "/ncnn/make_calibration.py", "--repo", CDEEP3M2, "--images",
                     calibration_images, "--out", cal, "--model", f], log) != 0:
                raise RuntimeError("int8 calibration failed:\n" + _tail(log))
            cmd.append(os.path.join(cal, "list.txt"))
        if _run(cmd, log) != 0:
            raise RuntimeError("model conversion failed:\n" + _tail(log))
        done.append(f + (" (with int8)" if need8 else ""))
    print("Model **%s** ready for prediction (%s)%s." % (
        name, ", ".join(fl), "; converted now: " + ", ".join(done) if done else ""))
    return {"model": name, "folder": d, "frames": fl}


# ----------------------------------------------------------------------------- preparing images for a model
# A model works on images that look like its training images: 8-bit, the same pixel size, similar contrast
# and noise. prepare_images() converts to 8-bit, shrinks and enhances with CDeep3M-anywhere's own
# tools/prepare_for_model.py, slice by slice. Volumes in MRC format (.mrc, .rec, .st, .ali) are read one
# slice at a time, from a file or straight from a web link (HTTP Range requests), so a volume never has
# to be downloaded or stored whole; only the prepared slices are written.
MRC_EXT = (".mrc", ".rec", ".st", ".ali", ".map")
LONG_PREDICTION = 15 * 60         # jobs estimated longer than this show a plan first and then run in the background
BACKGROUND_NOTE = ("\nThis answer ends here: tell the user it has started and that they can ask how far it is. "
                   "Do not wait for it or check it again now.")
MRC_MODES = {0: np.uint8, 1: np.int16, 2: np.float32, 6: np.uint16, 12: np.float16}
READ_MB_S = {"link": 60.0, "file": 300.0}    # measured: ~60 MB/s in total from cildata to one server
PREP_S_PER_MPIXEL = 15.0 / 257.6             # measured: 15 s for a 16051 x 16046 slice, 5x shrink + enhancement


def _prepared_meta(x):
    """The plan of prepared images, when x names them (or is what prepare_images returned)."""
    n = _name(x)
    if not isinstance(n, str) or os.path.sep in n or os.path.exists(n):
        return None
    try:
        return json.load(open(os.path.join(_prepared_dir(n), "prepared.json")))
    except (OSError, ValueError):
        return None


def _prepared_dir(name=None):
    d = os.path.join(_scratch(), "prepared")
    return os.path.join(d, name) if name else d


def _pfm():
    """CDeep3M-anywhere's tools/prepare_for_model.py, imported as a module."""
    tools = os.path.join(ANYWHERE, "tools")
    if not os.path.isfile(os.path.join(tools, "prepare_for_model.py")):
        raise RuntimeError("this CDeep3M-anywhere has no tools/prepare_for_model.py; it needs a newer "
                           "ARGUS-NCUVO image (0.4.4 or later)")
    if tools not in sys.path:
        sys.path.insert(0, tools)
    import prepare_for_model
    return prepare_for_model


def _is_link(x):
    return isinstance(x, str) and x.startswith(("http://", "https://"))


def _mrc_header(src):
    """(nx, ny, nz, dtype, data offset, pixel size in nm or None, total bytes) of an MRC file or link."""
    import struct
    if _is_link(src):
        req = urllib.request.Request(src, headers={"Range": "bytes=0-1023", "User-Agent": "cdeep3m-argus"})
        with urllib.request.urlopen(req, timeout=60) as r:
            h = r.read(1024)
            cr = r.headers.get("Content-Range", "")
            if r.status != 206 or "/" not in cr:
                raise RuntimeError("the server does not send parts of the file (no Range support): %s" % src)
            total = int(cr.rsplit("/", 1)[1])
    else:
        with open(src, "rb") as f:
            h = f.read(1024)
        total = os.path.getsize(src)
    nx, ny, nz, mode = struct.unpack("<4i", h[:16])
    if not (0 < nx < 1e6 and 0 < ny < 1e6 and 0 < nz < 1e6) or mode not in MRC_MODES:
        raise ValueError("not an MRC volume this can read (size %s x %s x %s, mode %s): %s" % (nx, ny, nz, mode, src))
    mx = struct.unpack("<i", h[28:32])[0]
    cx = struct.unpack("<f", h[40:44])[0]                  # cell size in Angstrom
    px = cx / mx / 10 if mx > 0 and cx > 0 else None
    ext = struct.unpack("<i", h[92:96])[0]
    dt = np.dtype(MRC_MODES[mode]).newbyteorder("<")
    off = 1024 + ext
    if total < off + nx * ny * nz * dt.itemsize:
        raise ValueError("%s is shorter than its header says (%d bytes)" % (src, total))
    return nx, ny, nz, dt, off, (round(px, 4) if px and px < 1e5 else None), total


def _read_mrc_slice(src, k, hdr):
    """Slice k as a 2-D array, top row first (as IMOD's mrc2tif writes it)."""
    nx, ny, _, dt, off, _, _ = hdr
    n = nx * ny * dt.itemsize
    lo = off + k * n
    if _is_link(src):
        buf = bytearray(n)
        view = memoryview(buf)
        for attempt in range(5):
            got = 0
            try:
                req = urllib.request.Request(src, headers={"Range": "bytes=%d-%d" % (lo, lo + n - 1),
                                                           "User-Agent": "cdeep3m-argus"})
                with urllib.request.urlopen(req, timeout=120) as r:
                    while got < n:
                        c = r.read(min(8 << 20, n - got))
                        if not c:
                            break
                        view[got:got + len(c)] = c
                        got += len(c)
                if got == n:
                    break
            except OSError:
                pass
            if attempt == 4:
                raise IOError("slice %d: read %d of %d bytes from %s" % (k, got, n, src))
            time.sleep(5 * (attempt + 1))
        a = np.frombuffer(buf, dtype=dt).reshape(ny, nx)
    else:
        a = np.array(np.memmap(src, dtype=dt, mode="r", offset=lo, shape=(ny, nx)))
    return np.flipud(a)


def _short_path(path):
    """A folder in the project as seen from the notebook's folder (cdeep3m/...), so tables stay narrow."""
    base = os.path.dirname(_workspace().rstrip("/"))
    p = os.path.abspath(path)
    return os.path.relpath(p, base) if p.startswith(base + os.sep) else p


def _short_source(src):
    """A web link as its file name (still a link) and site, so a report table is not stretched by a long URL."""
    if _is_link(src):
        from urllib.parse import urlparse
        u = urlparse(src)
        return "[%s](%s) on %s" % (os.path.basename(u.path) or u.netloc, src, u.netloc)
    return src


def _slice_list(spec, n):
    """slices=None (all), a list of numbers, or a text such as "0-31" or "0,5,10-12"."""
    if spec is None:
        return list(range(n))
    if isinstance(spec, int):
        spec = [spec]
    if isinstance(spec, str):
        out = []
        for part in spec.replace(" ", "").split(","):
            if "-" in part:
                a, b = part.split("-")
                out += range(int(a), int(b) + 1)
            elif part:
                out.append(int(part))
        spec = out
    bad = [k for k in spec if not 0 <= int(k) < n]
    if bad:
        raise ValueError("slice numbers must be 0..%d; got %s" % (n - 1, bad[:5]))
    return sorted(set(int(k) for k in spec))


def _source_info(source):
    """What prepare_images will read: kind, items (slice numbers or files), size of one item, etc."""
    if _is_cil(source):
        source = _cil().slices(source)
        if not source.get("ready"):
            raise RuntimeError("the record's images are large; confirm their download with the cil skill first")
    if isinstance(source, dict) and source.get("folder"):
        source = source["folder"]
    source = str(source)
    if _is_link(source) or source.lower().endswith(MRC_EXT):
        hdr = _mrc_header(source)
        nx, ny, nz, dt, _, px, total = hdr
        return {"kind": "mrc", "where": "link" if _is_link(source) else "file", "source": source, "count": nz,
                "width": nx, "height": ny, "bytes_per_slice": nx * ny * dt.itemsize, "dtype": str(dt.type.__name__),
                "pixel_nm": px, "total_bytes": total, "header": hdr}
    files = _check_folder(source, "preparation")
    from PIL import Image
    with Image.open(files[0]) as im:
        w, h = im.size
    return {"kind": "images", "where": "file", "source": os.path.abspath(source), "count": len(files), "files": files,
            "width": w, "height": h, "bytes_per_slice": os.path.getsize(files[0]), "dtype": None, "pixel_nm": None,
            "total_bytes": sum(os.path.getsize(f) for f in files)}


def _avail_memory():
    for path in ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"):
        try:
            lim = open(path).read().strip()
            if lim != "max" and int(lim) < 1 << 60:
                used = 0
                for u in ("/sys/fs/cgroup/memory.current", "/sys/fs/cgroup/memory/memory.usage_in_bytes"):
                    if os.path.exists(u):
                        used = int(open(u).read())
                        break
                return int(lim) - used
        except (OSError, ValueError):
            pass
    try:
        for line in open("/proc/meminfo"):
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024
    except OSError:
        pass
    return 8 << 30


def _prep_jobs(info, jobs=None):
    """Slices prepared at once: limited by CPUs and memory (a slice needs about 7x its raw size while
    it is converted; measured 3.7 GB for a 515 MB slice) and at most 4."""
    if jobs:
        return max(1, int(jobs))
    per = 7.2 * info["width"] * info["height"] * 2
    return max(1, min(4, cpu_count(), int(0.8 * _avail_memory() // per)))


def _prep_estimate(info, n, shrink, enhance, jobs):
    mpx = info["width"] * info["height"] / 1e6
    work = mpx * PREP_S_PER_MPIXEL * (1.0 if enhance else 0.3)
    read = info["bytes_per_slice"] / 1e6 / READ_MB_S[info["where"]]   # slices read at once share the bandwidth
    return n * (read + work / jobs)


def _out_name(info, k, nz_digits):
    if info["kind"] == "mrc":
        return "slice.%0*d.tif" % (nz_digits, k)
    return os.path.splitext(os.path.basename(info["files"][k]))[0] + ".tif"


def _prepare_one(source, kind, k, file_path, hdr, dst, shrink, enhance):
    """Read, convert and write one slice (runs in a worker process)."""
    import cv2
    pfm = _pfm()
    t = time.time()
    if kind == "mrc":
        a = _read_mrc_slice(source, k, hdr)
    else:
        a = cv2.imread(file_path, cv2.IMREAD_UNCHANGED)
        if a is None:
            raise IOError("cannot read %s" % file_path)
        if a.ndim == 3:
            a = cv2.cvtColor(a[:, :, :3], cv2.COLOR_BGR2GRAY)
    lo, hi = float(a.min()), float(a.max())
    b = pfm.to_8bit(a)
    del a
    if shrink != 1:
        b = cv2.resize(b, (round(b.shape[1] / shrink), round(b.shape[0] / shrink)), interpolation=cv2.INTER_AREA)
    sigma = None
    if enhance:
        b, sigma = pfm.enhance(b)
    tmp = os.path.join(os.path.dirname(dst), ".part", os.path.basename(dst))     # not seen as a slice until complete
    os.makedirs(os.path.dirname(tmp), exist_ok=True)
    cv2.imwrite(tmp, b)
    os.replace(tmp, dst)
    return {"slice": k, "file": os.path.basename(dst), "raw_min": lo, "raw_max": hi,
            "noise_sigma": None if sigma is None else round(float(sigma), 4), "seconds": round(time.time() - t, 1)}


def _run_prepare_job(out):
    """The preparation itself, from the plan in <out>/prepared.json; skips slices already written."""
    from joblib import Parallel, delayed
    meta = json.load(open(os.path.join(out, "prepared.json")))
    info = _source_info(meta["source"])
    hdr = info.get("header")
    digits = max(3, len(str(info["count"] - 1)))
    todo = [k for k in meta["slices"] if not os.path.exists(os.path.join(out, _out_name(info, k, digits)))]
    log = os.path.join(out, "slices.jsonl")
    with open(log, "a") as f:
        res = Parallel(n_jobs=min(meta["jobs"], max(1, len(todo))), return_as="generator_unordered")(
            delayed(_prepare_one)(info["source"], info["kind"], k, info["files"][k] if info["kind"] != "mrc" else None,
                                  hdr, os.path.join(out, _out_name(info, k, digits)), meta["shrink"], meta["enhance"])
            for k in todo)
        for r in res:
            f.write(json.dumps(r) + "\n")
            f.flush()
    shutil.rmtree(os.path.join(out, ".part"), ignore_errors=True)
    open(os.path.join(out, "DONE"), "w").write(time.strftime("%Y-%m-%d %H:%M:%S"))


def _prepare_state(name):
    out = _prepared_dir(name)
    try:
        meta = json.load(open(os.path.join(out, "prepared.json")))
    except (OSError, ValueError):
        raise FileNotFoundError("no prepared images %r in %s" % (name, _prepared_dir()))
    done = sorted(f for f in os.listdir(out) if f.lower().endswith(".tif"))
    rows = []
    try:
        rows = [json.loads(l) for l in open(os.path.join(out, "slices.jsonl")) if l.strip()]
    except (OSError, ValueError):
        pass
    finished = os.path.exists(os.path.join(out, "DONE")) and len(done) >= len(meta["slices"])
    running = _alive(meta.get("pid"), b"--prepare-job")
    return out, meta, done, rows, finished, running


def _for_model(model, px):
    """(shrink, enhance, note) that bring images of pixel size px to what a model works at."""
    z = ZOO.get(_model_key(model))
    if z is None:
        raise ValueError("unknown pretrained model %r; models() lists them" % model)
    mp, inp = _model_px(z), z.get("input") or {}
    enhance = bool(inp.get("enhance"))
    if not mp:
        return 1.0, enhance, "the model's pixel size is not known, so the size is kept"
    if not px:
        raise ValueError("the pixel size of these images is not recorded; pass pixel_nm=... (the user's value) "
                         "or shrink=... to prepare them for %s (it works at %g nm)" % (z["name"], mp))
    r = mp / float(px)
    if r <= 1.5:
        return 1.0, enhance, "%g nm images and the model's %g nm are close enough to keep the size%s%s" % (
            px, mp, "" if r >= 1 / 1.5 else " (the images are coarser; they are not enlarged)",
            "; enhanced as its training images were" if enhance else "")
    return round(r, 2), enhance, "%g nm images shrunk %g times to the model's %g nm%s" % (
        px, round(r, 2), mp, ", enhanced as its training images were" if enhance else "")


def prepare_images(source, name=None, model=None, shrink=None, enhance=None, slices=None, jobs=None, start=False,
                   pixel_nm=None):
    """Make images fit a model: 8-bit, shrunk to the pixel size the model works at and, when it was trained on
    enhanced images, enhanced (contrast stretch, denoising). With model=..., shrink and enhance are chosen from the
    images' pixel size (recorded in an MRC file, or pixel_nm=...) and the model's catalog entry; shrink= and
    enhance= set them directly. source: a folder or image, a CIL record, or an MRC volume (file or web link; read
    slice by slice, never downloaded whole). slices: e.g. "0-7" or [0, 5, 10]. Jobs estimated to take more than
    15 minutes show a plan; start=True then runs them in the background. Running it again with the same name
    continues where it stopped."""
    info = _source_info(source)
    ks = _slice_list(slices, info["count"])
    if pixel_nm:
        info["pixel_nm"] = float(pixel_nm)
    chosen = None
    if model is not None:
        ms, me, chosen = _for_model(model, info["pixel_nm"])
        shrink = ms if shrink is None else shrink
        enhance = me if enhance is None else enhance
    shrink = float(1 if shrink is None else shrink)
    enhance = bool(enhance)
    if shrink <= 0:
        raise ValueError("shrink must be positive (1 = keep the size)")
    if not name:
        base = os.path.splitext(os.path.basename(info["source"].rstrip("/")))[0] or "images"
        name = re.sub(r"[^A-Za-z0-9_.-]+", "_", base) + ("_shrink%g" % shrink if shrink != 1 else "") + ("_enh" if enhance else "")
    out = _prepared_dir(name)
    jobs = _prep_jobs(info, jobs)
    read_bytes = info["bytes_per_slice"] * len(ks)
    w2, h2 = round(info["width"] / shrink), round(info["height"] / shrink)
    out_bytes = w2 * h2 * len(ks)
    est = _prep_estimate(info, len(ks), shrink, enhance, jobs)
    large = est > LONG_PREDICTION
    px = info["pixel_nm"]
    prev = None
    try:
        prev = json.load(open(os.path.join(out, "prepared.json")))
    except (OSError, ValueError):
        pass
    if prev and _alive(prev.get("pid"), b"--prepare-job"):
        print("## Preparing images: %s\n\nThis preparation is already running (process %s); ask how far it is "
              "at any time." % (name, prev["pid"]))
        return {"name": name, "running": True}
    if prev and (prev["source"] != info["source"] or prev["shrink"] != shrink or prev["enhance"] != bool(enhance)):
        raise ValueError("prepared images %r already exist with other settings (source %s, shrink %g, enhance %s); "
                         "choose another name" % (name, _short_source(prev["source"]), prev["shrink"], prev["enhance"]))
    done = [k for k in ks if os.path.exists(os.path.join(out, _out_name(info, k, max(3, len(str(info["count"] - 1))))))]
    print("## Preparing images%s: %s\n" % (": plan" if large and not start else "", name))
    print("**Settings used**\n")
    print("| Setting | Value | Meaning |\n|---|---|---|")
    print("| source | %s | %s |" % (_short_source(info["source"]), "MRC volume, read slice by slice from the %s" % info["where"]
                                    if info["kind"] == "mrc" else "folder of images"))
    print("| slices | %s of %d | which slices are prepared |" % (
        "all %d" % len(ks) if len(ks) == info["count"] else "%d (%s)" % (len(ks), _ranges(ks)), info["count"]))
    print("| shrink | %g | images are made %g times smaller in each direction (area averaging) |" % (shrink, shrink))
    print("| enhance | %s | contrast stretch, denoising, contrast stretch, as for CDeep3M's \"enhanced\" training data |"
          % ("yes" if enhance else "no"))
    print("| jobs | %d | slices prepared at once (limited by CPUs and memory) |" % jobs)
    if chosen:
        print("\nShrink and enhance chosen for the model %s: %s." % (_model_key(model), chosen))
    print("\n| | Input | Prepared |\n|---|---|---|")
    print("| Size per slice | %d x %d%s | %d x %d, 8-bit |" % (info["width"], info["height"],
                                                             ", %s" % info["dtype"] if info["dtype"] else "", w2, h2))
    print("| Pixel size | %s | %s |" % ("%g nm (as recorded in the file)" % px if px else "not recorded",
                                        "%g nm" % round(px * shrink, 3) if px else "—"))
    print("| Data | %s to read | %s to write, in the temporary folder (%.0f GB free) |" % (
        _size(read_bytes), _size(out_bytes), _free_gb(_scratch())))
    print("\nEstimated time: about %s%s." % (_fmt_time(est), ", mostly reading over the network" if info["where"] == "link" else ""))
    if done:
        print("%d of these slices are already prepared and are skipped." % len(done))
    if out_bytes * 1.2 > _free_gb(_scratch()) * 1e9:
        print("\nNot enough space in the temporary folder for the prepared slices; nothing was started.")
        return {"name": name, "started": False, "reason": "space"}
    if large and not start:
        print("\nNothing has started yet; the preparation starts only when the user confirms. It runs in the "
              "background and can be followed by asking how far it is.")
        return {"name": name, "started": False, "estimated_seconds": est}
    _pfm()                                                   # fail now, not in the background
    os.makedirs(out, exist_ok=True)
    meta = {"name": name, "source": info["source"], "kind": info["kind"], "slices": ks, "count": info["count"],
            "shrink": shrink, "enhance": bool(enhance), "jobs": jobs, "pixel_nm_input": px,
            "pixel_nm": round(px * shrink, 4) if px else None, "width": w2, "height": h2,
            "estimated_seconds": round(est), "started": time.strftime("%Y-%m-%d %H:%M:%S"), "pid": None}
    if os.path.exists(os.path.join(out, "DONE")):
        os.remove(os.path.join(out, "DONE"))
    json.dump(meta, open(os.path.join(out, "prepared.json"), "w"), indent=1)
    here = os.path.dirname(os.path.abspath(__file__))
    cmd = [sys.executable, os.path.join(here, "cdeep3m_lib.py"), "--prepare-job", out]
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([here, os.environ.get("PYTHONPATH", "")]).rstrip(os.pathsep))
    t0 = time.time()
    if large:
        p = subprocess.Popen(cmd, start_new_session=True, stdout=open(os.path.join(out, "job.log"), "a"),
                             stderr=subprocess.STDOUT, env=env)
        meta["pid"] = p.pid
        json.dump(meta, open(os.path.join(out, "prepared.json"), "w"), indent=1)
        print("\nStarted in the background (process %d). Name: `%s`. It keeps running between questions; ask how "
              "far the preparation is at any time. If it stops, the same request continues where it stopped."
              % (p.pid, name))
        print(BACKGROUND_NOTE)
        return {"name": name, "started": True, "pid": p.pid, "folder": out}
    rc = _run(cmd, os.path.join(out, "job.log"), env=env)
    if rc != 0:
        raise RuntimeError("preparation failed:\n%s" % _tail(os.path.join(out, "job.log")))
    return prepare_status(name, _took=time.time() - t0)


def _ranges(ks):
    out, i = [], 0
    while i < len(ks):
        j = i
        while j + 1 < len(ks) and ks[j + 1] == ks[j] + 1:
            j += 1
        out.append("%d" % ks[i] if i == j else "%d-%d" % (ks[i], ks[j]))
        i = j + 1
    return ", ".join(out) if len(out) <= 6 else ", ".join(out[:6]) + ", …"


def prepare_status(name, _took=None):
    """How far a preparation is: slices done, speed, time left; and, when finished, what was made."""
    name = _name(name)
    out, meta, done, rows, finished, running = _prepare_state(name)
    n = len(meta["slices"])
    state = "finished" if finished else "running" if running else "stopped (the same request continues it)"
    print("## Prepared images: %s — %s\n" % (name, state))
    print("| | |\n|---|---|")
    print("| Slices prepared | %d of %d |" % (min(len(done), n), n))
    print("| Size | %d x %d, 8-bit%s |" % (meta["width"], meta["height"],
                                           ", %g nm pixels" % meta["pixel_nm"] if meta.get("pixel_nm") else ""))
    print("| Shrink, enhance | %g, %s |" % (meta["shrink"], "yes" if meta["enhance"] else "no"))
    print("| Folder (temporary) | `%s`, %s |" % (out, _size(_du(out))))
    if rows:
        secs = [r["seconds"] for r in rows]
        print("| Time per slice | %.1f s on average, %d at once |" % (sum(secs) / len(secs), meta["jobs"]))
        sig = [r["noise_sigma"] for r in rows if r.get("noise_sigma") is not None]
        if sig:
            print("| Noise estimate before denoising | %.3f to %.3f |" % (min(sig), max(sig)))
    if _took is not None:
        print("| Time | %s |" % _fmt_time(_took))
    elif running and rows:
        el = time.time() - time.mktime(time.strptime(meta["started"], "%Y-%m-%d %H:%M:%S"))
        rate = len(rows) / max(el, 1)
        print("| Time left | about %s |" % _fmt_time((n - len(done)) / max(rate, 1e-9)))
    if not finished and not running:
        err = _tail(os.path.join(out, "job.log"), 5).strip()
        if err:
            print("\nLast lines of its log:\n\n```\n%s\n```" % err)
    if finished:
        print("\nTo segment them, pass the name `%s` as the images." % name)
    return {"name": name, "finished": finished, "running": running, "folder": out, "done": len(done), "slices": n,
            "pixel_nm": meta.get("pixel_nm")}


# ----------------------------------------------------------------------------- prediction
def _stamp():
    return time.strftime("%Y%m%d-%H%M%S")


def predict(images, model="sbem-mitochondria", name=None, start=False, gpus=None, block=None, keep=None, to=None,
            **overrides):
    """Segment the images in a folder (or one image, prepared images, a CIL record). Settings: frames, augspeed,
    device, precision, threshold. A prediction expected to take more than 15 minutes shows a plan; start=True
    then runs it in the background in blocks of slices (gpus: how many GPUs or which; keep: which results to
    save, default probability and mask; to: another folder for the results)."""
    model = _model_key(model)
    s = _effective(overrides)
    px, imaging, source = _data_info(images)
    pm = _prepared_meta(images)
    if pm:
        out_, _, done_, _, finished_, _ = _prepare_state(pm["name"])
        if not finished_:
            raise RuntimeError("prepared images %r are not finished (%d of %d slices); ask how far the preparation is"
                               % (pm["name"], len(done_), len(pm["slices"])))
        images = out_
    elif isinstance(images, dict) and images.get("folder"):
        images = images["folder"]
    elif _is_cil(images):
        got = _cil().slices(images)
        if not got.get("ready"):
            return {"name": None, "ready": False, "reason": "the record's images are large; confirm the download first"}
        images = got["folder"]
    files = _check_folder(images, "prediction")
    est, _ = _predict_estimate(files, s, _workers(s, gpus))
    if est > LONG_PREDICTION or start or to or block:
        if not name:
            src = pm["name"] if pm else os.path.basename(os.path.abspath(images).rstrip("/"))
            name = "%s_%s" % (model, re.sub(r"[^A-Za-z0-9_.-]+", "_", src))
        return _predict_long(images, files, model, name, s, source if source != str(images) else images, px, imaging,
                             start, gpus, block, keep, to)
    name = name or "%s_%s" % (model, _stamp())
    gpu = _gpu()
    print("## Prediction: %s\n" % name)
    print("**Settings used**\n")
    print(_settings_table(dict(s, model=model, images=source if source != str(images) else images),
                          ["model", "images", "frames", "augspeed", "device", "precision", "threshold"]))
    if model in ZOO and (px or imaging):
        rating, note = _fit(ZOO[model], px, imaging)
        print("\nModel fit for these images: **%s** (%s)." % (rating, note))
    print(flush=True)
    get_model(model, frames=s["frames"])
    work = os.path.join(_scratch(), "predict", name)
    shutil.rmtree(work, ignore_errors=True)
    os.makedirs(os.path.dirname(work), exist_ok=True)
    log = work + ".log"
    if os.path.exists(log):
        os.remove(log)
    env = dict(os.environ)
    if s["precision"] != "auto":
        env["NCNN_PRECISION"] = s["precision"]
    dev = {"auto": "auto", "gpu": "vulkan", "cpu": "cpu"}[s["device"]]
    t0 = time.time()
    rc = _run([CDEEP3M2 + "/runprediction.sh", "--models", ",".join(s["frames"]), "--denoise", "0",
               "--augspeed", s["augspeed"], "--backend", "ncnn", "--device", dev,
               _model_path(model), images, work], log, cwd=CDEEP3M2, env=env)
    took = time.time() - t0
    if rc != 0 or not os.path.isfile(os.path.join(work, "DONE")):
        err = _tail(os.path.join(work, "ERROR"), 5) + _tail(log)
        raise RuntimeError("prediction failed (exit %s):\n%s" % (rc, err))
    out = os.path.join(_workspace(), "predictions", name)
    shutil.rmtree(out, ignore_errors=True)
    os.makedirs(out)
    probs = sorted(glob.glob(os.path.join(work, "ensembled", "Segmented_*.png")))
    shutil.copytree(os.path.join(work, "ensembled"), os.path.join(out, "probability"), dirs_exist_ok=True)
    if os.path.isdir(os.path.join(work, "overlay")):
        shutil.copytree(os.path.join(work, "overlay"), os.path.join(out, "overlay"))
    masks = _write_masks(os.path.join(out, "probability"), os.path.join(out, "mask"), s["threshold"])
    used = re.findall(r"[Rr]unning prediction with ncnn on ([^\n(]+)", _tail(os.path.join(work, "logs", "prediction.log"), 400))
    meta = {"name": name, "model": model, "images": os.path.abspath(images), "source": source, "image_files": [os.path.basename(f) for f in files],
            "settings": {k: s[k] for k in ("frames", "augspeed", "device", "precision", "threshold")},
            "seconds": round(took, 1), "device_used": used[-1].strip() if used else dev, "gpu": gpu}
    json.dump(meta, open(os.path.join(out, "prediction.json"), "w"), indent=1)
    shutil.rmtree(work, ignore_errors=True)
    print("**Result**\n")
    print("| | |\n|---|---|")
    print("| Images segmented | %d |" % len(probs))
    print("| Time | %s (%s per image) |" % (_fmt_time(took), _fmt_time(took / max(1, len(probs)))))
    print("| Ran on | %s |" % meta["device_used"])
    print("| Probability maps (0–255) | `%s/probability` |" % out)
    print("| Masks (probability > %s) | `%s/mask` |" % (s["threshold"], out))
    print("| Overlays on the images | `%s/overlay` |" % out)
    print("\nPrediction name: `%s`" % name)
    _saved_line(out)
    return {"name": name, "folder": out, "probability": probs, "masks": masks, "seconds": took}


def _write_masks(prob_dir, mask_dir, threshold):
    from PIL import Image
    os.makedirs(mask_dir, exist_ok=True)
    out = []
    for p in sorted(glob.glob(os.path.join(prob_dir, "Segmented_*.png"))):
        a = np.array(Image.open(p).convert("L"))
        m = os.path.join(mask_dir, os.path.basename(p).replace("Segmented_", "Mask_"))
        Image.fromarray(((a > threshold * 255) * 255).astype(np.uint8)).save(m)
        out.append(m)
    return out


def _name(x):
    """Functions accept a name or the dict an earlier step returned (predict, prepare_training, train)."""
    return x["name"] if isinstance(x, dict) and "name" in x else x


def _prediction_folder(prediction):
    prediction = _name(prediction)
    if os.path.isdir(prediction):
        return prediction
    d = os.path.join(_workspace(), "predictions", prediction)
    if not os.path.isdir(d):
        raise FileNotFoundError("no prediction %r in %s" % (prediction, os.path.dirname(d)))
    return d


# ----------------------------------------------------------------------------- long predictions, in blocks
# A prediction expected to take longer than LONG_PREDICTION runs in the background, split into blocks of
# slices. Each block is one runprediction.sh run; its results go straight to the result folder, so a
# block that finished is never redone: after a stop or a pod restart the same request continues with the
# blocks still missing. With several GPUs, one block runs per GPU at a time. 3fm and 5fm look at
# neighbouring slices, so their blocks read 2 extra slices on each side and keep only their own.
# Seconds per Mpixel of one slice: (once per network, per variant). The fixed part is the CPU work around
# the model (reading, tiling, merging, writing). Measured: RTX 3090 pod, 10.3-Mpixel slices, 1fm, 50 s with
# 8 variants and 31 s with 1; CPU pod, 740 s for one 7.8-Mpixel image with 1fm (8 variants).
SEC_PER_MPIXEL = {"gpu": (2.75, 0.26), "cpu": (0.0, 11.8)}
BYTES_PER_PIXEL = {"probability": 0.5, "mask": 0.05, "overlay": 2.0}   # rough PNG sizes, for the space check
KEEP_ALL = ("probability", "mask", "overlay")


def _variants(frame, augspeed):
    base = 8 if frame == "1fm" else 16
    return 1 if int(augspeed) == 10 else max(1, base // int(augspeed))


def _vulkan_gpus():
    """[(Vulkan index, name)] of the discrete GPUs ncnn can use (asked in a separate process)."""
    code = ("import json, ncnn\nout = []\nfor i in range(ncnn.get_gpu_count()):\n"
            "    g = ncnn.get_gpu_info(i)\n    n = g.device_name() if hasattr(g, 'device_name') else 'GPU %d' % i\n"
            "    out.append([i, n, g.type()])\nprint(json.dumps(out))")
    try:
        r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
        return [(i, n) for i, n, t in json.loads(r.stdout.strip().splitlines()[-1]) if t == 0]
    except Exception:
        return []


def _workers(s, gpus=None):
    """The devices blocks run on: one entry per GPU, or the CPU once."""
    if s["device"] != "cpu":
        found = _vulkan_gpus()
        if gpus is not None:
            want = list(range(int(gpus))) if isinstance(gpus, int) else [int(g) for g in gpus]
            found = [g for k, g in enumerate(found) if k in want]
        if found:
            return [{"device": "vulkan", "gpu": i, "label": "%s (GPU %d)" % (n, k)} for k, (i, n) in enumerate(found)]
        if s["device"] == "gpu":
            raise RuntimeError("no GPU found for device=gpu")
    n = int(os.environ.get("CDEEP3M_CPU_WORKERS", "1"))
    return [{"device": "cpu", "gpu": 0, "label": "CPU"} for _ in range(n)]


def _predict_estimate(files, s, workers):
    from PIL import Image
    with Image.open(files[0]) as im:
        mpx = im.size[0] * im.size[1] / 1e6
    kind = "cpu" if workers[0]["device"] == "cpu" else "gpu"
    fixed, per_variant = SEC_PER_MPIXEL[kind]
    per_slice = mpx * sum(fixed + per_variant * _variants(f, s["augspeed"]) for f in s["frames"])
    return per_slice * len(files) / len(workers), mpx


def _blocks(n, nworkers, block=None):
    if not block:
        block = max(8, min(64, -(-n // (4 * nworkers))))
    return [(a, min(n, a + int(block))) for a in range(0, n, int(block))]


def _digits(n):
    return max(4, len(str(n)))


def _block_done(out, a, b, n):
    return all(os.path.exists(os.path.join(out, "probability", "Segmented_%0*d.png" % (_digits(n), i + 1)))
               for i in range(a, b))


def _job_file(out):
    return os.path.join(out, "prediction_job.json")


def _predict_long(images, files, model, name, s, source, px, imaging, start, gpus, block, keep, to):
    keep = tuple(keep) if keep else ("probability", "mask")
    bad = [k for k in keep if k not in KEEP_ALL]
    if bad or "probability" not in keep:
        raise ValueError("keep must include 'probability' and may add 'mask' and 'overlay'")
    workers = _workers(s, gpus)
    est, mpx = _predict_estimate(files, s, workers)
    n = len(files)
    blocks = _blocks(n, len(workers), block)
    ctx = 2 if any(f in ("3fm", "5fm") for f in s["frames"]) else 0
    if ctx:
        est *= 1 + 2.0 * ctx / max(1, blocks[0][1] - blocks[0][0])
    out = os.path.join(to or os.path.join(_workspace(), "predictions"), name)
    need = sum(BYTES_PER_PIXEL[k] for k in keep) * mpx * 1e6 * n
    have = _du(out) if os.path.isdir(out) else 0
    free = _free_gb(out) * 1e9
    job = None
    try:
        job = json.load(open(_job_file(out)))
    except (OSError, ValueError):
        pass
    running = bool(job and _alive(job.get("pid"), b"--predict-job"))
    if job and not running and (job["model"] != model or job["frames"] != s["frames"]
                                or int(job["augspeed"]) != int(s["augspeed"]) or job["n"] != n
                                or job["images"] != os.path.abspath(images)):
        raise ValueError("a prediction named %r already exists with other images or settings; choose another name" % name)
    left = [(a, b) for a, b in blocks if not (job and _block_done(out, a, b, n))]
    done = len(blocks) - len(left)
    if not left and not running:
        print("## Prediction: %s — already finished\n" % name)
        print("All %d blocks of this prediction are already finished, so there is nothing to run. Results: `%s`."
              % (len(blocks), _short_path(out)))
        print("To run it again, delete it first or choose another name.")
        return {"name": name, "started": False, "finished": True, "folder": out}
    est_all, est = est, est * sum(b - a for a, b in left) / n
    print("## Prediction%s: %s\n" % (": plan" if not start else "", name))
    print("**Settings used**\n")
    print(_settings_table(dict(s, model=model, images=source), ["model", "images", "frames", "augspeed", "device",
                                                                "precision", "threshold"]))
    if model in ZOO and (px or imaging):
        rating, note = _fit(ZOO[model], px, imaging)
        print("\nModel fit for these images: **%s** (%s)." % (rating, note))
    print("\n| | |\n|---|---|")
    print("| Images | %d, %.1f Mpixel each |" % (n, mpx))
    print("| Runs on | %s |" % (", ".join(w["label"] for w in workers) if workers[0]["device"] != "cpu" else "the CPU"))
    print("| Blocks | %d of up to %d slices%s, one per %s at a time; finished blocks are kept |" % (
        len(blocks), blocks[0][1] - blocks[0][0], " (each also reads %d neighbouring slices on each side)" % ctx if ctx else "",
        "GPU" if workers[0]["device"] != "cpu" else "run"))
    print("| Estimated time | about %s |" % (_fmt_time(est) if not done else "%s for the %d blocks left (about %s for all)"
                                              % (_fmt_time(est), len(left), _fmt_time(est_all))))
    print("| Results | `%s`: %s, about %s |" % (_short_path(out), ", ".join(keep), _size(need)))
    print("| Space there | %.1f GB free |" % (free / 1e9))
    if running:
        print("\nThis prediction is already running (process %s); ask how far it is at any time." % job["pid"])
        return {"name": name, "running": True}
    if done:
        print("\n%d of the %d blocks %s already finished and %s skipped." % (done, len(blocks), *(("is", "is") if done == 1 else ("are", "are"))))
    if need - have > free * 0.95:
        print("\nNot enough space for the results; nothing was started. Free space, keep less (keep=...), or "
              "write them elsewhere (to=...).")
        return {"name": name, "started": False, "reason": "space", "bytes_needed": need}
    if not start:
        print("\nNothing has started yet; the prediction starts only when the user confirms. It runs in the "
              "background, block by block, and can be followed by asking how far it is.")
        return {"name": name, "started": False, "estimated_seconds": est}
    get_model(model, frames=s["frames"])
    os.makedirs(os.path.join(out, "probability"), exist_ok=True)
    job = {"name": name, "model": model, "model_path": _model_path(model), "images": os.path.abspath(images),
           "source": source, "files": [os.path.abspath(f) for f in files], "n": n, "frames": s["frames"],
           "augspeed": s["augspeed"], "device": s["device"], "precision": s["precision"], "threshold": s["threshold"],
           "keep": list(keep), "workers": workers, "blocks": blocks, "context": ctx, "out": out,
           "estimated_seconds": round(est_all), "started": time.strftime("%Y-%m-%d %H:%M:%S"), "pid": None,
           "pixel_nm": px}
    for f in ("FINISHED", "STOP"):
        if os.path.exists(os.path.join(out, f)):
            os.remove(os.path.join(out, f))
    json.dump(job, open(_job_file(out), "w"), indent=1)
    here = os.path.dirname(os.path.abspath(__file__))
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([here, os.environ.get("PYTHONPATH", "")]).rstrip(os.pathsep))
    if s["precision"] != "auto":
        env["NCNN_PRECISION"] = s["precision"]
    wd = os.path.join(_scratch(), "predict", name)
    os.makedirs(wd, exist_ok=True)
    p = subprocess.Popen([sys.executable, os.path.join(here, "cdeep3m_lib.py"), "--predict-job", out],
                         start_new_session=True, stdout=open(os.path.join(wd, "job.log"), "a"),
                         stderr=subprocess.STDOUT, env=env)
    job["pid"] = p.pid
    json.dump(job, open(_job_file(out), "w"), indent=1)
    print("\nStarted in the background (process %d). Prediction name: `%s`. It keeps running between questions; "
          "ask how far it is at any time. If it stops, the same request continues with the blocks still missing."
          % (p.pid, name))
    print(BACKGROUND_NOTE)
    return {"name": name, "started": True, "pid": p.pid, "folder": out}


def _run_block(job, a, b, worker):
    """One block: link its slices (with context) into a folder, run runprediction.sh, keep its own slices."""
    n, ctx, out = job["n"], job["context"], job["out"]
    lo, hi = max(0, a - ctx), min(n, b + ctx)
    wd = os.path.join(_scratch(), "predict", job["name"], "block_%05d" % a)
    shutil.rmtree(wd, ignore_errors=True)
    inp = os.path.join(wd, "input")
    os.makedirs(inp)
    for j in range(lo, hi):
        src = job["files"][j]
        os.symlink(src, os.path.join(inp, "z%06d%s" % (j, os.path.splitext(src)[1].lower())))
    work = os.path.join(wd, "work")
    t0 = time.time()
    rc = _run([CDEEP3M2 + "/runprediction.sh", "--models", ",".join(job["frames"]), "--denoise", "0",
               "--augspeed", job["augspeed"], "--backend", "ncnn", "--device", worker["device"],
               "--gpu", worker["gpu"], job["model_path"], inp, work], os.path.join(wd, "run.log"), cwd=CDEEP3M2)
    if rc != 0 or not os.path.isfile(os.path.join(work, "DONE")):
        raise RuntimeError("block %d-%d failed (exit %s): %s" % (a, b - 1, rc, (_tail(os.path.join(work, "ERROR"), 3)
                                                                              + _tail(os.path.join(wd, "run.log"), 8)).strip()))
    dg = _digits(n)
    for i in range(a, b):
        local = i - lo + 1
        for kind, sub, pre in (("probability", "ensembled", "Segmented_"), ("overlay", "overlay", "overlay_")):
            if kind not in job["keep"]:
                continue
            src = glob.glob(os.path.join(work, sub, "%s%04d.*" % (pre, local)))
            if not src:
                raise RuntimeError("block %d-%d: no %s for slice %d" % (a, b - 1, kind, i))
            d = os.path.join(out, kind)
            os.makedirs(d, exist_ok=True)
            ext = os.path.splitext(src[0])[1]
            name = "%s%0*d%s" % (pre if kind == "overlay" else "Segmented_", dg, i + 1, ext)
            if kind == "probability":                       # written last-but-atomically: it marks the slice done
                shutil.copy(src[0], os.path.join(d, ".tmp_" + name))
                os.replace(os.path.join(d, ".tmp_" + name), os.path.join(d, name))
            else:
                shutil.copy(src[0], os.path.join(d, name))
        if "mask" in job["keep"]:
            from PIL import Image
            pr = np.array(Image.open(os.path.join(out, "probability", "Segmented_%0*d.png" % (dg, i + 1))).convert("L"))
            os.makedirs(os.path.join(out, "mask"), exist_ok=True)
            Image.fromarray(((pr > job["threshold"] * 255) * 255).astype(np.uint8)).save(
                os.path.join(out, "mask", "Mask_%0*d.png" % (dg, i + 1)))
    used = re.findall(r"[Rr]unning prediction with ncnn on ([^\n(]+(?:\([^)]*\))?)",
                      _tail(os.path.join(work, "logs", "prediction.log"), 400))
    shutil.rmtree(wd, ignore_errors=True)
    return {"block": [a, b], "seconds": round(time.time() - t0, 1), "worker": worker["label"],
            "device_used": used[-1].strip() if used else worker["device"], "finished": time.strftime("%Y-%m-%d %H:%M:%S")}


def _run_predict_job(out):
    import queue
    import threading
    job = json.load(open(_job_file(out)))
    n = job["n"]
    todo = queue.Queue()
    for a, b in job["blocks"]:
        if not _block_done(out, a, b, n):
            todo.put((a, b))
    log = os.path.join(out, "blocks.jsonl")
    lock = threading.Lock()
    failed = []

    def work(worker):
        while not os.path.exists(os.path.join(out, "STOP")):
            try:
                a, b = todo.get_nowait()
            except queue.Empty:
                return
            with lock:
                open(os.path.join(out, "running_%05d" % a), "w").write(json.dumps(
                    {"block": [a, b], "worker": worker["label"], "since": time.time()}))
            r = None
            for attempt in range(2):
                try:
                    r = _run_block(job, a, b, worker)
                    break
                except Exception as e:
                    err = str(e)
            with lock:
                try:
                    os.remove(os.path.join(out, "running_%05d" % a))
                except OSError:
                    pass
                with open(log, "a") as f:
                    f.write(json.dumps(r if r else {"block": [a, b], "failed": err[-1500:], "worker": worker["label"],
                                                    "finished": time.strftime("%Y-%m-%d %H:%M:%S")}) + "\n")
            if not r:
                failed.append((a, b))
                return                                       # this device failed twice; leave the rest to others

    ts = [threading.Thread(target=work, args=(w,)) for w in job["workers"]]
    for k, t in enumerate(ts):
        t.start()
        if k + 1 < len(ts):
            time.sleep(20)                                   # stagger: preprocessing of the first block is CPU-heavy
    for t in ts:
        t.join()
    if all(_block_done(out, a, b, n) for a, b in job["blocks"]):
        probs = sorted(glob.glob(os.path.join(out, "probability", "Segmented_*.png")))
        meta = {"name": job["name"], "model": job["model"], "images": job["images"], "source": job["source"],
                "image_files": [os.path.basename(f) for f in job["files"]],
                "settings": {k: job[k] for k in ("frames", "augspeed", "device", "precision", "threshold")},
                "seconds": round(time.time() - time.mktime(time.strptime(job["started"], "%Y-%m-%d %H:%M:%S")), 1),
                "device_used": ", ".join(sorted(set(w["label"] for w in job["workers"]))), "blocks": len(job["blocks"]),
                "keep": job["keep"], "count": len(probs)}
        json.dump(meta, open(os.path.join(out, "prediction.json"), "w"), indent=1)
        open(os.path.join(out, "FINISHED"), "w").write(time.strftime("%Y-%m-%d %H:%M:%S"))
        shutil.rmtree(os.path.join(_scratch(), "predict", job["name"]), ignore_errors=True)


def prediction_status(name):
    """How far a long prediction is: blocks and slices done, speed, time left; the result when finished."""
    name = _name(name)
    out = _prediction_folder(name)
    try:
        job = json.load(open(_job_file(out)))
    except (OSError, ValueError):
        print("## Prediction: %s — finished\n\nThis prediction ran in one go; its results are in `%s`." % (name, out))
        return {"name": name, "finished": True, "folder": out}
    n = job["n"]
    rows = []
    try:
        rows = [json.loads(l) for l in open(os.path.join(out, "blocks.jsonl")) if l.strip()]
    except (OSError, ValueError):
        pass
    running = _alive(job.get("pid"), b"--predict-job")
    finished = os.path.exists(os.path.join(out, "FINISHED"))
    stopped = os.path.exists(os.path.join(out, "STOP"))
    done_blocks = [(a, b) for a, b in job["blocks"] if _block_done(out, a, b, n)]
    slices = len(glob.glob(os.path.join(out, "probability", "Segmented_*.png")))
    fails = [r for r in rows if r.get("failed") and tuple(r["block"]) not in set(map(tuple, done_blocks))]
    state = ("finished" if finished else "running" if running else "stopped" if stopped
             else "not running (interrupted or failed)")
    print("## Prediction status: %s — %s\n" % (name, state))
    print("| | |\n|---|---|")
    print("| Slices done | %d of %d |" % (slices, n))
    print("| Blocks done | %d of %d |" % (len(done_blocks), len(job["blocks"])))
    print("| Runs on | %s |" % ", ".join(w["label"] for w in job["workers"]))
    ok = [r for r in rows if not r.get("failed")]
    if ok:
        per = sum(r["seconds"] for r in ok) / sum(r["block"][1] - r["block"][0] for r in ok)
        print("| Speed | %s per slice on one %s |" % (_fmt_time(per), "GPU" if job["workers"][0]["device"] != "cpu" else "run"))
    else:
        per = job["estimated_seconds"] * len(job["workers"]) / max(1, n)
    spent = 0.0
    for f in sorted(glob.glob(os.path.join(out, "running_*"))):
        try:
            r = json.load(open(f))
            # work already done on blocks under way, capped at what those blocks should take
            spent += min(time.time() - r["since"], 0.9 * per * (r["block"][1] - r["block"][0]))
            if running:
                print("| Now | slices %d–%d on %s, for %s |" % (r["block"][0], r["block"][1] - 1, r["worker"],
                                                              _fmt_time(time.time() - r["since"])))
        except (OSError, ValueError):
            pass
    if running:
        left = max(0.0, (n - slices) * per - spent) / len(job["workers"])
        print("| Time left | about %s%s |" % (_fmt_time(left), "" if ok else " (estimate; measured after the first block)"))
    print("| %s | `%s`, %s (%.1f GB free) |" % ("Results" if finished else "Results so far", _short_path(out),
                                                _size(_du(out)), _free_gb(out)))
    for r in fails[-3:]:
        print("\nBlock %d–%d failed on %s: %s" % (r["block"][0], r["block"][1] - 1, r["worker"], r["failed"][-400:]))
    if not running and not finished:
        print("\nThe same request that started it continues with the blocks still missing.")
    if finished:
        print("\nPrediction name: `%s`. Probability maps in `%s/probability`%s." % (
            name, _short_path(out), ", masks in `%s/mask`" % _short_path(out) if "mask" in job["keep"] else ""))
    return {"name": name, "finished": finished, "running": running, "slices_done": slices, "slices": n, "folder": out}


def stop_prediction(name):
    """Stop a long prediction. Finished blocks are kept; the same request continues later."""
    name = _name(name)
    out = _prediction_folder(name)
    job = json.load(open(_job_file(out)))
    open(os.path.join(out, "STOP"), "w").write(time.strftime("%Y-%m-%d %H:%M:%S"))
    if _alive(job.get("pid"), b"--predict-job"):
        try:
            os.killpg(job["pid"], signal.SIGTERM)
        except OSError:
            pass
        for _ in range(30):
            if not _alive(job.get("pid"), b"--predict-job"):
                break
            time.sleep(1)
    for f in glob.glob(os.path.join(out, "running_*")):
        os.remove(f)
    return prediction_status(name)


# ----------------------------------------------------------------------------- evaluation and figures
def _pairs(prediction, labels):
    from PIL import Image
    d = _prediction_folder(prediction)
    probs = sorted(glob.glob(os.path.join(d, "probability", "Segmented_*.png")))
    labs = _check_folder(labels, "labels")
    if len(labs) < len(probs):
        raise ValueError("%d predictions but only %d label images" % (len(probs), len(labs)))
    meta = {}
    try:
        meta = json.load(open(os.path.join(d, "prediction.json")))
    except (OSError, ValueError):
        pass
    names = meta.get("image_files") or [os.path.basename(p) for p in probs]
    out = []
    for i, p in enumerate(probs):
        pr = np.array(Image.open(p).convert("L"))
        lb = np.array(Image.open(labs[i]).convert("L")) > 0
        if pr.shape != lb.shape:
            raise ValueError("size differs: %s %s vs %s %s" % (os.path.basename(p), pr.shape, labs[i], lb.shape))
        out.append((names[i] if i < len(names) else os.path.basename(p), os.path.basename(labs[i]), pr, lb))
    return d, meta, out


def evaluate(prediction, labels, threshold=None):
    """Score a prediction against expert labels (sorted order pairs the files): Dice, IoU, precision, recall."""
    s = _effective({"threshold": threshold})
    d, meta, pairs = _pairs(prediction, labels)
    t = s["threshold"]
    print("## Evaluation: %s\n" % os.path.basename(d))
    print("Threshold %s (a pixel is the object when its probability is above it); labels from `%s`, paired "
          "with the images in sorted order.\n" % (t, labels))
    rows, TP, FP, FN = [], 0, 0, 0
    print("| Image | Label | Dice | IoU | Precision | Recall |\n|---|---|---|---|---|---|")
    for img, lab, pr, lb in pairs:
        m = pr > t * 255
        tp, fp, fn = int((m & lb).sum()), int((m & ~lb).sum()), int((~m & lb).sum())
        TP, FP, FN = TP + tp, FP + fp, FN + fn
        r = _scores(tp, fp, fn)
        rows.append(dict(image=img, label=lab, tp=tp, fp=fp, fn=fn, **r))
        print("| %s | %s | %.4f | %.4f | %.4f | %.4f |" % (img, lab, r["dice"], r["iou"], r["precision"], r["recall"]))
    tot = _scores(TP, FP, FN)
    print("| **All %d images** | | **%.4f** | **%.4f** | **%.4f** | **%.4f** |" % (
        len(rows), tot["dice"], tot["iou"], tot["precision"], tot["recall"]))
    print("\nOverall scores pool the pixels of all images; the mean of the per-image Dice is %.4f." %
          float(np.mean([r["dice"] for r in rows])))
    path = os.path.join(d, "evaluation.csv")
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("Scores saved to `%s`." % path)
    return {"per_image": rows, "overall": tot, "csv": path}


def compare(predictions, labels, threshold=None):
    """Compare two or more predictions of the same images against the same labels: overall scores side
    by side, per-image Dice with the change from the first, how many images improved, and a bar chart.
    The first prediction is the reference."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    s = _effective({"threshold": threshold})
    t = s["threshold"]
    preds = [_name(p) for p in predictions]
    if len(preds) < 2:
        raise ValueError("compare needs at least two predictions")
    res = {}
    for p in preds:
        d, meta, pairs = _pairs(p, labels)
        per, TP, FP, FN = [], 0, 0, 0
        for img, lab, pr, lb in pairs:
            m = pr > t * 255
            tp, fp, fn = int((m & lb).sum()), int((m & ~lb).sum()), int((~m & lb).sum())
            TP, FP, FN = TP + tp, FP + fp, FN + fn
            per.append((img, _scores(tp, fp, fn)["dice"]))
        res[p] = {"model": meta.get("model", "?"), "overall": _scores(TP, FP, FN), "per_image": per,
                  "fp": FP, "fn": FN}
    ref = preds[0]
    imgs = [i for i, _ in res[ref]["per_image"]]
    for p in preds[1:]:
        if [i for i, _ in res[p]["per_image"]] != imgs:
            raise ValueError("%s and %s were not made from the same images" % (ref, p))
    print("## Comparison (reference: %s)\n" % ref)
    print("Threshold %s; labels from `%s`; overall scores pool the pixels of all %d images.\n" % (t, labels, len(imgs)))
    print("| Prediction | Model | Dice | IoU | Precision | Recall | Pixels predicted wrongly | Pixels missed |")
    print("|---|---|---|---|---|---|---|---|")
    for p in preds:
        o = res[p]["overall"]
        print("| %s | %s | %.4f | %.4f | %.4f | %.4f | %d | %d |" % (p, res[p]["model"], o["dice"], o["iou"],
                                                               o["precision"], o["recall"], res[p]["fp"], res[p]["fn"]))
    for p in preds[1:]:
        o, r = res[p]["overall"], res[ref]["overall"]
        print("| change, %s vs %s | | %+.4f | %+.4f | %+.4f | %+.4f | %+d | %+d |" % (
            p, ref, o["dice"] - r["dice"], o["iou"] - r["iou"], o["precision"] - r["precision"],
            o["recall"] - r["recall"], res[p]["fp"] - res[ref]["fp"], res[p]["fn"] - res[ref]["fn"]))
    print("\n**Dice per image**\n")
    print("| Image | " + " | ".join(preds) + " | " + " | ".join("change, %s" % p for p in preds[1:]) + " |")
    print("|---|" + "---|" * (2 * len(preds) - 1))
    for k, img in enumerate(imgs):
        vals = [res[p]["per_image"][k][1] for p in preds]
        print("| %s | %s | %s |" % (img, " | ".join("%.4f" % v for v in vals),
                                    " | ".join("%+.4f" % (v - vals[0]) for v in vals[1:])))
    for p in preds[1:]:
        diffs = [res[p]["per_image"][k][1] - res[ref]["per_image"][k][1] for k in range(len(imgs))]
        up, down = sum(x > 0 for x in diffs), sum(x < 0 for x in diffs)
        print("\n%s against %s: Dice higher on %d of %d images, lower on %d, unchanged on %d." % (
            p, ref, up, len(imgs), down, len(imgs) - up - down))
    names = ["dice", "iou", "precision", "recall"]
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.6))
    for ax, k in zip(axes, names):
        vals = [res[p]["overall"][k] for p in preds]
        bars = ax.bar(range(len(preds)), vals, color=["#1f4e79", "#c0504d", "#4f8f3a", "#8064a2"][:len(preds)])
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.01, "%.4f" % v, ha="center", fontsize=9)
        ax.set_xticks(range(len(preds)))
        ax.set_xticklabels(preds, rotation=15, fontsize=8)
        ax.set_ylim(0, 1.05)
        ax.set_title({"iou": "IoU"}.get(k, k.capitalize()))
    fig.suptitle("Overall scores, threshold %s" % t)
    fig.tight_layout()
    path = os.path.join(_prediction_folder(preds[-1]), "comparison_scores.png")
    fig.savefig(path, dpi=110)
    plt.close(fig)
    shown = _for_display(path)
    print("\nChart saved: `%s`" % shown)
    return {"predictions": res, "figure": shown}


def _scores(tp, fp, fn):
    return {"dice": 2 * tp / max(1, 2 * tp + fp + fn), "iou": tp / max(1, tp + fp + fn),
            "precision": tp / max(1, tp + fp), "recall": tp / max(1, tp + fn)}


def _pick_slices(names, slices):
    """Positions of the requested slices. When every image name ends in a number (slice.005.tif from a volume),
    the numbers are those; otherwise slices count from 1 in sorted order."""
    want = _slice_list(slices, 10 ** 9) if not isinstance(slices, (list, tuple)) else [int(k) for k in slices]
    nums = [re.findall(r"(\d+)", os.path.splitext(os.path.basename(f))[0]) for f in names]
    if all(nums) and len(set(int(x[-1]) for x in nums)) == len(nums):
        where = {int(x[-1]): i for i, x in enumerate(nums)}
        missing = [k for k in want if k not in where]
        if missing:
            raise ValueError("no slice %s in this result; it has slices %s" % (
                ", ".join(map(str, missing)), _ranges(sorted(where))))
        return [where[k] for k in want], "slice numbers of the volume"
    bad = [k for k in want if not 1 <= k <= len(names)]
    if bad:
        raise ValueError("slices are counted 1..%d here; got %s" % (len(names), bad))
    return [k - 1 for k in want], "positions counted from 1"


def show(prediction, labels=None, n=3, threshold=None, filename=None, slices=None):
    """Figure of the first n images, or of the given slices (slices=[1, 5] or "10-12": a volume's slice numbers,
    else positions counted from 1): image, probability, mask, and with labels the expert label and an
    agreement map (green both, red predicted only, blue label only). Returns the PNG path."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    from PIL import Image
    s = _effective({"threshold": threshold})
    t = s["threshold"]
    d = _prediction_folder(prediction)
    meta = json.load(open(os.path.join(d, "prediction.json")))
    imgs = _images(meta["images"])
    allp = sorted(glob.glob(os.path.join(d, "probability", "Segmented_*.png")))
    alll = _check_folder(labels, "labels") if labels else None
    idx = _pick_slices(imgs, slices)[0] if slices is not None else list(range(min(n, len(allp))))
    probs = [allp[i] for i in idx]
    imgs = [imgs[i] for i in idx]
    labs = [alll[i] for i in idx] if alll else None
    cols = ["Image", "Probability", "Mask (p > %s)" % t] + (["Expert label", "Agreement"] if labs else [])
    fig, axes = plt.subplots(len(probs), len(cols), figsize=(3.2 * len(cols), 3.3 * len(probs)), squeeze=False)
    for i, p in enumerate(probs):
        pr = np.array(Image.open(p).convert("L"))
        m = pr > t * 255
        panels = [np.array(Image.open(imgs[i]).convert("L")), pr, m]
        if labs:
            lb = np.array(Image.open(labs[i]).convert("L")) > 0
            ag = np.zeros(m.shape + (3,), np.uint8)
            ag[m & lb] = (40, 170, 70)
            ag[m & ~lb] = (220, 50, 40)
            ag[~m & lb] = (40, 90, 220)
            panels += [lb, ag]
        for j, im in enumerate(panels):
            ax = axes[i][j]
            ax.imshow(im, cmap=None if im.ndim == 3 else "gray")
            ax.set_xticks([]); ax.set_yticks([])
            if i == 0:
                ax.set_title(cols[j], fontsize=11)
        axes[i][0].set_ylabel(os.path.basename(imgs[i]), fontsize=9)
    if labs:
        fig.legend(handles=[Patch(color=(40/255, 170/255, 70/255), label="both"),
                            Patch(color=(220/255, 50/255, 40/255), label="predicted only"),
                            Patch(color=(40/255, 90/255, 220/255), label="label only")],
                   loc="lower center", ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0.04 if labs else 0, 1, 1))
    path = os.path.join(d, filename or "comparison.png")
    fig.savefig(path, dpi=110)
    plt.close(fig)
    shown = _for_display(path)
    print("Figure saved: `%s`" % shown)
    return shown


# ----------------------------------------------------------------------------- training
def prepare_training(images, labels, name=None):
    """Turn labelled slices (images + matching binary label images) into training data."""
    from PIL import Image
    im, lb = _check_folder(images, "training images"), _check_folder(labels, "training labels")
    if len(im) != len(lb):
        raise ValueError("%d images but %d labels" % (len(im), len(lb)))
    s0, s1 = Image.open(im[0]).size, Image.open(lb[0]).size
    if s0 != s1:
        raise ValueError("image size %s differs from label size %s" % (s0, s1))
    name = name or "data_" + _stamp()
    out = os.path.join(_scratch(), "training_data", name)
    shutil.rmtree(out, ignore_errors=True)
    os.makedirs(out)
    log = out + ".log"
    t0 = time.time()
    if _run(["python3", "PreprocessTrainingData.py", images, labels, "0", out], log, cwd=CDEEP3M2) != 0 \
            or not glob.glob(os.path.join(out, "*.h5")):
        raise RuntimeError("training data preparation failed:\n" + _tail(log))
    size = sum(os.path.getsize(f) for f in glob.glob(os.path.join(out, "*"))) / 1e9
    json.dump({"images": os.path.abspath(images), "labels": os.path.abspath(labels), "slices": len(im)},
              open(os.path.join(out, "source.json"), "w"), indent=1)
    print("## Training data: %s\n" % name)
    print("| | |\n|---|---|")
    print("| Labelled slices | %d (%d x %d) |" % (len(im), s0[0], s0[1]))
    print("| Augmented training files | %.1f GB in `%s` |" % (size, out))
    print("| Time | %s |" % _fmt_time(time.time() - t0))
    print("\nTraining data name: `%s` (temporary: kept only while the pod runs)" % name)
    return {"name": name, "folder": out}


def _data_folder(data):
    data = _name(data)
    if os.path.isdir(data) and glob.glob(os.path.join(data, "*.h5")):
        return data
    d = os.path.join(_scratch(), "training_data", data)
    if not glob.glob(os.path.join(d, "*.h5")):
        raise FileNotFoundError("no training data %r; run prepare_training() first (it is lost when the pod stops)" % data)
    return d


def _run_dir(name):
    """Training runs (checkpoints of ~200 MB each) stay in the temporary folder with their training
    data: a run cannot continue without that data anyway. finish_training() keeps the result."""
    return os.path.join(_scratch(), "runs", name)


def _alive(pid, marker=b"train.sh"):
    """True while the training launcher runs. A finished child of this process stays a zombie until it is
    reaped, so reap it when it is ours; otherwise read its state, and check it is still our train.sh
    (after a pod restart the number can belong to another process)."""
    if not pid:
        return False
    try:
        if os.waitpid(pid, os.WNOHANG)[0] == pid:
            return False
    except ChildProcessError:
        pass
    except OSError:
        return False
    try:
        if open("/proc/%d/stat" % pid).read().rsplit(")", 1)[1].split()[0] in ("Z", "X"):
            return False
        return marker in open("/proc/%d/cmdline" % pid, "rb").read()
    except (OSError, IndexError):
        return False


def train(model, training_data, name=None, start=False, **overrides):
    """Fine-tune a model (or train from scratch with model=None) in the background.
    Without start=True it only shows the plan. Settings: frames, updates, learning_rate, iter_size, batch,
    device, threads, checkpoint_every. Running it again with the same name continues a stopped run."""
    model = _model_key(model)
    from_scratch = model is None
    if from_scratch and "learning_rate" not in overrides and "learning_rate" not in _saved():
        overrides["learning_rate"] = 0.01
    s = _effective(overrides)
    data = _data_folder(training_data)
    base = model or "sbem-mitochondria"          # export needs a model of the same layout as a template
    name = name or "run_" + _stamp()
    rd = _run_dir(name)
    gpu = _gpu()
    spu = _seconds_per_update(s, gpu if s["device"] != "cpu" else None)
    total = spu * s["updates"] * len(s["frames"])
    print("## Training %s: %s\n" % ("plan" if not start else "started", name))
    print("**Settings used**\n")
    print(_settings_table(dict(s, model="none (from scratch)" if from_scratch else model, data=_name(training_data)),
                          ["model", "data", "frames", "updates", "learning_rate", "iter_size", "batch",
                           "device", "threads", "checkpoint_every"]))
    print("\nHardware: %s, %d CPUs. Estimated time: about %s (%.1f s per update%s)." % (
        gpu or "no GPU", s["threads"], _fmt_time(total), spu,
        ", networks trained one after another" if len(s["frames"]) > 1 else ""))
    info = {}
    try:
        info = json.load(open(os.path.join(rd, "run.json")))
    except (OSError, ValueError):
        pass
    if info and _alive(info.get("pid")):
        print("\nThis run is already training (process %s); ask how it is going at any time." % info["pid"])
        return {"name": name, "running": True}
    if not start:
        print("\nNothing has started yet; training starts only when you confirm.")
        return {"name": name, "started": False, "estimated_seconds": total}
    get_model(base, frames=s["frames"])
    os.makedirs(rd, exist_ok=True)
    if os.path.exists(os.path.join(rd, "STOP")):
        os.remove(os.path.join(rd, "STOP"))
    dev = {"auto": "auto", "gpu": "cuda", "cpu": "cpu"}[s["device"]]
    lines = ["cd %s" % ANYWHERE]
    for f in s["frames"]:
        fd = os.path.join(_model_path(base), f)
        out = os.path.join(rd, f)
        args = ["python3", "-m", "trainer.train", "--model", f, "--deploy", os.path.join(fd, "deploy.prototxt"),
                "--data", data, "--out", out, "--max-iter", s["updates"], "--base-lr", s["learning_rate"],
                "--iter-size", s["iter_size"], "--batch", s["batch"], "--threads", s["threads"],
                "--device", dev, "--checkpoint-every", s["checkpoint_every"], "--keep", 1,
                "--progress-dir", os.path.join(out, "progress")]
        if not from_scratch:
            args += ["--weights", _caffemodel(fd)]
        lines += ['[ -f "%s/STOP" ] && exit 0' % rd, "mkdir -p %s" % out,
                  " ".join('"%s"' % a for a in args) + ' >> "%s/train.log" 2>&1 || exit 1' % out]
    lines.append('echo done > "%s/FINISHED"' % rd)
    script = os.path.join(rd, "train.sh")
    open(script, "w").write("\n".join(lines) + "\n")
    if os.path.exists(os.path.join(rd, "FINISHED")):
        os.remove(os.path.join(rd, "FINISHED"))
    p = subprocess.Popen(["bash", script], start_new_session=True, stdout=open(os.path.join(rd, "launcher.log"), "a"),
                         stderr=subprocess.STDOUT, env=dict(os.environ, PYTHONPATH=ANYWHERE))
    info = {"name": name, "pid": p.pid, "base_model": base, "from_scratch": from_scratch, "data": data,
            "settings": {k: s[k] for k in ("frames", "updates", "learning_rate", "iter_size", "batch", "device",
                                           "threads", "checkpoint_every")},
            "started": time.strftime("%Y-%m-%d %H:%M:%S"), "gpu": gpu}
    json.dump(info, open(os.path.join(rd, "run.json"), "w"), indent=1)
    print("\nStarted in the background (process %d). Run name: `%s`. It keeps running between questions; "
          "ask how the training is going at any time." % (p.pid, name))
    print(BACKGROUND_NOTE)
    return {"name": name, "started": True, "pid": p.pid, "folder": rd}


def training_status(name, plot=True):
    """Progress of a training run: updates done, loss, speed, time left, and a loss curve."""
    name = _name(name)
    rd = _run_dir(name)
    try:
        info = json.load(open(os.path.join(rd, "run.json")))
    except (OSError, ValueError):
        raise FileNotFoundError("no training run %r in %s" % (name, os.path.dirname(rd)))
    running = _alive(info.get("pid"))
    finished = os.path.exists(os.path.join(rd, "FINISHED"))
    stopped = os.path.exists(os.path.join(rd, "STOP"))
    state = "finished" if finished else "running" if running else "stopped" if stopped else "not running (failed or interrupted)"
    print("## Training status: %s — %s\n" % (name, state))
    print("| Network | Updates | Last loss | Average loss | Speed | Time left |\n|---|---|---|---|---|---|")
    curves, frames_out = {}, []
    for f in info["settings"]["frames"]:
        prog = os.path.join(rd, f, "progress")
        st = {}
        for j in glob.glob(os.path.join(prog, "*.json")):
            st = json.load(open(j))
        rows = []
        for c in glob.glob(os.path.join(prog, "*.csv")):
            rows = list(csv.DictReader(open(c)))
        if rows:
            curves[f] = ([int(r["update"]) for r in rows], [float(r["loss_reported"]) for r in rows])
        done = int(rows[-1]["update"]) if rows else int(st.get("update", 0))
        total = info["settings"]["updates"]
        spu = float(np.median([float(r["seconds_per_update"]) for r in rows[-50:]])) if rows else None
        avg = float(np.mean(curves[f][1][-16:])) if rows else None
        left = _fmt_time(spu * (total - done)) if (spu and done < total and running) else "—"
        print("| %s | %d of %d | %s | %s | %s | %s |" % (
            f, done, total, "%.4f" % curves[f][1][-1] if rows else "—", "%.4f" % avg if avg else "—",
            "%.1f s/update" % spu if spu else "—", left))
        frames_out.append({"frame": f, "updates": done, "of": total, "seconds_per_update": spu, "avg_loss": avg})
    if state.startswith("not running"):
        for f in info["settings"]["frames"]:
            t = _tail(os.path.join(rd, f, "train.log"), 8)
            if t:
                print("\nEnd of the %s log:\n```\n%s```" % (f, t))
    fig = None
    if plot and curves:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.figure(figsize=(7, 3.5))
        for f, (x, y) in curves.items():
            k = max(1, min(16, len(y)))
            plt.plot(x, y, alpha=0.3)
            plt.plot(x[k - 1:], np.convolve(y, np.ones(k) / k, mode="valid"), label="%s (average of %d)" % (f, k))
        plt.xlabel("update"); plt.ylabel("training loss"); plt.legend(); plt.title("Training loss: " + name)
        plt.tight_layout()
        fig = os.path.join(rd, "loss.png")
        plt.savefig(fig, dpi=110)
        plt.close()
        fig = _for_display(fig)
        print("\nLoss curve saved: `%s`" % fig)
    return {"name": name, "state": state, "networks": frames_out, "loss_figure": fig}


def stop_training(name):
    """Stop a run; it saves its progress. train() with the same name and start=True continues it."""
    name = _name(name)
    rd = _run_dir(name)
    info = json.load(open(os.path.join(rd, "run.json")))
    open(os.path.join(rd, "STOP"), "w").write(time.strftime("%Y-%m-%d %H:%M:%S"))
    if _alive(info.get("pid")):
        os.killpg(os.getpgid(info["pid"]), signal.SIGTERM)
        for _ in range(60):
            if not _alive(info["pid"]):
                break
            time.sleep(1)
    print("Run `%s` stopped; its progress is saved and it can be continued." % name)
    return training_status(name, plot=False)


# ----------------------------------------------------------------------------- storage
# What the project keeps (persistent, counted against the storage quota) and what sits in the
# temporary folder. Each entry: (kind, label, root folder, kept).
def _areas():
    return [("model", "trained model", _models_dir(), True),
            ("prediction", "prediction", os.path.join(_workspace(), "predictions"), True),
            ("pretrained", "downloaded pretrained model", _zoo_dir(), False),
            ("run", "training run", os.path.join(_scratch(), "runs"), False),
            ("training_data", "training data", os.path.join(_scratch(), "training_data"), False),
            ("prepared", "prepared images", _prepared_dir(), False)]


def _du(path):
    if os.path.isfile(path):
        return os.path.getsize(path)
    n = 0
    for root, _, files in os.walk(path):
        for f in files:
            try:
                n += os.lstat(os.path.join(root, f)).st_size
            except OSError:
                pass
    return n


def _size(n):
    return "%.1f GB" % (n / 1e9) if n >= 1e9 else "%.0f MB" % (n / 1e6) if n >= 1e6 else "%.0f KB" % (n / 1e3)


def _items():
    out = []
    for kind, label, root, kept in _areas():
        for d in sorted(glob.glob(os.path.join(root, "*"))):
            if os.path.isdir(d):
                out.append({"kind": kind, "label": label, "name": os.path.basename(d), "path": d, "kept": kept,
                            "bytes": _du(d), "date": time.strftime("%Y-%m-%d %H:%M", time.localtime(os.path.getmtime(d)))})
    return out


def _saved_line(path):
    """One line after something was written to the project folder: its size and the folder's total."""
    print("\nSaved to persistent storage: %s; this project's CDeep3M folder now holds %s (%.1f GB free). "
          "To see or free space: ask what CDeep3M is storing." % (_size(_du(path)), _size(_du(_workspace())),
                                                                 _free_gb(_workspace())))


def storage():
    """What CDeep3M keeps for this project and what is in the temporary folder, with sizes."""
    items = _items()
    ws = _workspace()
    print("## CDeep3M storage\n")
    print("**Kept** in `%s` (persistent storage: survives pod restarts, counts against the quota): **%s**, "
          "%.1f GB free.\n" % (ws, _size(_du(ws)), _free_gb(ws)))
    kept = sorted([i for i in items if i["kept"]], key=lambda i: -i["bytes"])
    if kept:
        print("| What | Name | Size | Last changed |\n|---|---|---|---|")
        for i in kept:
            print("| %s | %s | %s | %s |" % (i["label"], i["name"], _size(i["bytes"]), i["date"]))
    else:
        print("Nothing yet: no trained models or predictions.")
    sc = _scratch()
    tmp = sorted([i for i in items if not i["kept"]], key=lambda i: -i["bytes"])
    print("\n**Temporary** in `%s` (lost when the pod stops; pretrained models download again on use): "
          "**%s**, %.1f GB free.\n" % (sc, _size(_du(sc)), _free_gb(sc)))
    if tmp:
        print("| What | Name | Size | Last changed |\n|---|---|---|---|")
        for i in tmp:
            print("| %s | %s | %s | %s |" % (i["label"], i["name"], _size(i["bytes"]), i["date"]))
    else:
        print("Empty.")
    print("\nAnything listed can be deleted by name; nothing is deleted without the user's confirmation.")
    return {"kept_bytes": _du(ws), "temporary_bytes": _du(sc), "items": items}


def delete(names, kind=None, confirm=False):
    """Delete trained models, predictions, downloaded pretrained models, training runs or training data
    by name. Without confirm=True it only shows what would be deleted and its size."""
    names = [_name(n) for n in (names if isinstance(names, (list, tuple)) else [names])]
    items = _items()
    found, problems = [], []
    for n in names:
        hit = [i for i in items if i["name"] == str(n) and (kind is None or i["kind"] == kind)]
        if not hit:
            problems.append("`%s`: not found%s (the storage report lists what there is)" % (n, " as a %s" % kind if kind else ""))
        elif len(hit) > 1:
            problems.append("`%s` is both %s; say which (kind=%s)" % (
                n, " and ".join("a " + h["label"] for h in hit), " or ".join('"%s"' % h["kind"] for h in hit)))
        else:
            found.append(hit[0])
    for i in found:
        if i["kind"] == "run":
            try:
                pid = json.load(open(os.path.join(i["path"], "run.json"))).get("pid")
            except (OSError, ValueError):
                pid = None
            if _alive(pid):
                problems.append("`%s` is still training; stop it first" % i["name"])
                found.remove(i)
        if i["kind"] == "prediction":
            try:
                pid = json.load(open(_job_file(i["path"]))).get("pid")
            except (OSError, ValueError):
                pid = None
            if _alive(pid, b"--predict-job"):
                problems.append("`%s` is still running; stop it first" % i["name"])
                found.remove(i)
        if i["kind"] == "prepared":
            try:
                pid = json.load(open(os.path.join(i["path"], "prepared.json"))).get("pid")
            except (OSError, ValueError):
                pid = None
            if _alive(pid, b"--prepare-job"):
                problems.append("`%s` is still being prepared; wait for it to finish" % i["name"])
                found.remove(i)
    print("## Delete\n")
    if found:
        print("| What | Name | Size | Where |\n|---|---|---|---|")
        for i in found:
            print("| %s | %s | %s | %s |" % (i["label"], i["name"], _size(i["bytes"]),
                                           "persistent storage" if i["kept"] else "temporary folder"))
    for p in problems:
        print("\n- " + p)
    total = sum(i["bytes"] for i in found)
    if found and not confirm:
        print("\nNothing has been deleted. This frees %s; it happens only when the user confirms." % _size(total))
        return {"deleted": [], "would_delete": [i["name"] for i in found], "bytes": total}
    done = []
    for i in found:
        roots = [os.path.realpath(r) for _, _, r, _ in _areas()]
        real = os.path.realpath(i["path"])
        if os.path.dirname(real) not in roots:          # only a direct entry of a CDeep3M folder
            print("\n- `%s`: not inside a CDeep3M folder, left alone" % i["name"])
            continue
        shutil.rmtree(real)
        done.append(i["name"])
    if done:
        print("\nDeleted %d item%s, %s freed. Persistent storage now holds %s (%.1f GB free)." % (
            len(done), "" if len(done) == 1 else "s", _size(sum(i["bytes"] for i in found if i["name"] in done)),
            _size(_du(_workspace())), _free_gb(_workspace())))
    return {"deleted": done, "bytes": sum(i["bytes"] for i in found if i["name"] in done)}


def finish_training(name, model_name=None):
    """Turn a training run into a model for predict(): export, re-estimate BatchNorm, convert to ncnn."""
    name = _name(name)
    rd = _run_dir(name)
    info = json.load(open(os.path.join(rd, "run.json")))
    if _alive(info.get("pid")):
        raise RuntimeError("run %s is still training; wait for it or stop_training(%r) first" % (name, name))
    model_name = model_name or name
    if model_name in ZOO:
        raise ValueError("choose a model name that is not a pretrained model's")
    md = os.path.join(_models_dir(), model_name)
    log = os.path.join(rd, "finish.log")
    print("## New model: %s\n" % model_name)
    print("| Network | Updates trained | Exported |\n|---|---|---|")
    done = []
    for f in info["settings"]["frames"]:
        ck = os.path.join(rd, f, "latest.pt")
        if not os.path.isfile(ck):
            print("| %s | 0 | no checkpoint, skipped |" % f)
            continue
        base = os.path.join(_model_path(info["base_model"]), f)
        if not os.path.isdir(base):
            get_model(info["base_model"], frames=f)
        fd = os.path.join(md, f)
        os.makedirs(os.path.join(fd, "trainedmodel"), exist_ok=True)
        shutil.copy(os.path.join(base, "deploy.prototxt"), fd)
        out = os.path.join(fd, "trainedmodel", "%s_trained.caffemodel" % f)
        rc = _run(["python3", "-m", "trainer.export_caffemodel", "--deploy", os.path.join(base, "deploy.prototxt"),
                   "--checkpoint", ck, "--template", _caffemodel(base), "--out", out, "--data", info["data"],
                   "--threads", info["settings"]["threads"]], log, cwd=ANYWHERE, env=dict(os.environ, PYTHONPATH=ANYWHERE))
        if rc != 0:
            raise RuntimeError("export failed:\n" + _tail(log))
        shutil.rmtree(os.path.join(fd, "ncnn"), ignore_errors=True)
        if _run([ANYWHERE + "/ncnn/convert_model.sh", os.path.join(fd, "deploy.prototxt"), out,
                 os.path.join(fd, "ncnn")], log) != 0:
            raise RuntimeError("conversion failed:\n" + _tail(log))
        upd = int((re.findall(r"update (\d+)\)", _tail(log, 30)) or ["0"])[-1])
        print("| %s | %d | yes |" % (f, upd))
        done.append(f)
    json.dump({"base_model": "none (from scratch)" if info["from_scratch"] else info["base_model"],
               "run": name, "updates": info["settings"]["updates"], "settings": info["settings"],
               "made": time.strftime("%Y-%m-%d %H:%M:%S")}, open(os.path.join(md, "source.json"), "w"), indent=1)
    print("\nNew model `%s` (networks: %s) saved in `%s`; it can now segment images." % (model_name, ", ".join(done), md))
    _saved_line(md)
    return {"model": model_name, "folder": md, "frames": done}


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] in ("--prepare-job", "--predict-job"):
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import cdeep3m_lib as _lib                     # workers import the module by name
        if sys.argv[1] == "--prepare-job":
            _lib._run_prepare_job(sys.argv[2])
        else:
            _lib._run_predict_job(sys.argv[2])
