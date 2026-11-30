---
name: cdeep3m
description: Segment electron microscopy images with CDeep3M deep learning — mitochondria, membranes, synapses, synaptic vesicles. 13 pretrained model-zoo models (by name or CIL ID) and which fits which data; images from a folder, a Cell Image Library record or an MRC volume (file or web link, read slice by slice); prepare images for a model (8-bit, shrink, enhance); fine-tune or train (GPU or CPU, in the background), track training, evaluate (Dice, IoU), compare, show segmentations; per-run or project settings; storage use and deleting.
---

# CDeep3M segmentation

Everything is done by the functions of `cdeep3m_lib`, shipped with this skill. Call them; do not
call CDeep3M's shell scripts or write your own segmentation, training or scoring code. Each function
prints a Markdown report that begins with the settings it used: present that report as printed, under
its own heading (do not add another heading above it), with at most one sentence of your own around it.
Talk to the user about images, models, training and results in plain words; function names and code
are for your scripts, not for the answer.

```python
import importlib, cdeep3m_lib as cd
importlib.reload(cd)          # pick up the current version
```

This file and the table below are the whole interface: call the functions directly, without opening
`cdeep3m_lib.py` first. Each function's arguments are its settings (`cd.settings()` lists them).

**Do only what the request asks, in one script.** Pick the functions from the table that answer it
and stop there. A question about what is possible, what is available or how long something would take
is answered with reports (`environment`, `models`, `settings`, `sample_data`): nothing is downloaded,
prepared, trained or predicted for it. Downloads, data preparation, prediction and training happen
only when the user asks for that work.

Use the user's words for files and folders; when they give none, the sample data
(`cd.sample_data()`) is there for trying things out.

## Which function for which request

| The user wants to … | Call (exact argument names) |
|---|---|
| know what hardware, folders and speed to expect | `cd.environment()` |
| see or change settings | `cd.settings()`; for this request only pass them as arguments; for the whole project `cd.set_defaults(updates=..., ...)` |
| know which models exist | `cd.models(target=..., imaging=...)` (both optional) |
| know which model suits some images | `cd.suggest_models(images, target=..., pixel_nm=..., imaging=...)` |
| try the sample data | `cd.sample_data()` |
| make images fit a model: 8-bit, shrunk to the model's pixel size, enhanced when it expects that; also MRC volumes (a file or a web link) | `cd.prepare_images(source, model=..., slices="0-7", name=...)`: shrink and enhance are chosen for the model (`shrink=`, `enhance=`, `pixel_nm=` set them when the user gives them); longer than 15 minutes it shows a plan, and `start=True` starts it |
| follow a preparation | `cd.prepare_status(name)` |
| segment images | `cd.predict(images, model=..., name=...)`; a prediction longer than 15 minutes shows a plan, and `start=True` starts it in the background (`gpus=` how many GPUs, `keep=` which results, `to=` another folder) |
| follow a long prediction / stop it | `cd.prediction_status(name)` / `cd.stop_prediction(name)` |
| score a segmentation against expert labels | `cd.evaluate(prediction, labels)` |
| compare two or more models or settings on the same images | `cd.compare([prediction1, prediction2, ...], labels)` (first = reference) → embed the chart |
| see a segmentation | `cd.show(prediction, labels=..., slices=[1, 5])` (`slices` optional: a volume's slice numbers, otherwise positions from 1; default the first 3) → embed the returned PNG with `![...](path)` |
| prepare labelled slices for training | `cd.prepare_training(images, labels, name=...)` |
| train or fine-tune | `cd.train(model, training_data, name=...)` first (plan only), then the same call with `start=True` |
| follow training | `cd.training_status(name)` → embed the loss curve |
| stop / continue training | `cd.stop_training(name)` / `cd.train(model, training_data, name=..., start=True)` |
| use the trained network | `cd.finish_training(name, model_name=...)`, then `cd.predict(images, model=model_name)` |
| see what CDeep3M is storing and how much space it takes | `cd.storage()` |
| delete trained models, predictions, downloaded models, training runs or training data | `cd.delete(names)` (a name or a list; `kind=...` only when the report asks) |

Wherever a function takes a prediction, training data, run or model, pass either its name or what the
earlier function returned. A pretrained model can also be given by its CIL model ID (e.g. `50689`).
`images` can be a folder, one image, prepared images by name, or a Cell Image Library record ID (e.g. `11923`),
whose images are fetched for you; to find records, use the `cil` skill. `model=None` in `train` trains from scratch (learning rate 0.01 unless the user sets one);
otherwise it fine-tunes the given model, the usual and much faster way.

## Rules

1. **Training needs the user's go-ahead.** Call `train(...)` without `start=True` first, show the plan
   (settings and estimated time) and ask whether to start. Start only after the user agrees, in a
   later request, with exactly the settings shown. The same for a preparation or a prediction longer than
   15 minutes: `prepare_images` and `predict` then show the plan (time, and for predictions blocks, GPUs and
   space for the results), and `start=True` follows after the user agrees. Shorter ones simply run.
2. **Training, large preparations and long predictions run in the background.** With `start=True`,
   `train`, `prepare_images` and `predict` return at once, and the answer ends there: never wait, sleep or
   check again in the same answer. Report `training_status`, `prepare_status` or `prediction_status`
   when the user asks. Running the same request again continues a stopped one where it stopped.
3. **Settings are named, not invented.** Use only the settings `cd.settings()` lists. When the user
   asks to change something, pass the matching setting; if nothing matches, say so.
4. **Pairing for scores:** `evaluate` and `show` pair predictions and labels in sorted file order.
   Make sure the label folder holds the labels of the same images, in the same order.
5. **Model fit:** pretrained models are trained on one pixel size. When the pixel size of the images is
   known (a CIL record, prepared images of a volume that records it, or the user says it), the report
   states the fit; pass it on to the user.
6. Pretrained models, prepared images, training data and training runs live in the temporary folder `/tmp/cdeep3m`
   (large; lost when the pod stops). Own trained models (from `finish_training`), predictions and
   settings are kept in the project folder `cdeep3m/` next to the notebook. When a pod restart has
   cleared a run, prepare the data and start it again.
   Embed figures with the path the function prints.
7. **Deleting needs the user's go-ahead.** `delete` without `confirm=True` shows what would be deleted
   and its size, and deletes nothing. Delete only after the user agrees, in a later request, with
   `confirm=True` and the same names. Delete only through `delete`, never with shell commands.
