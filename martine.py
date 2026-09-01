#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
MaRTiNE: Magenta RealTime Numerical Explorer
============================================
Version 1.0 - 9/1/2026
Developed by Patrick Feaster (griffonage.com)

A single, version-toggleable tool for exploring embedding-space
"numerical prompting" with Google's Magenta RealTime, versions 1 (MRT1)
and 2 (MRT2), with a Tkinter GUI that lets you set up a sweep ("survey") 
over any of the generation parameters by specifying, per parameter:

    (a) a fixed value
    (b) an arbitrary list of values ("5, 10, 17.5")
    (c) a range with a step increment ("0-768 step 1", "5-10 step 0.2")
        (not offered for Text prompt, since a numeric range doesn't apply)

IMPORTANT — virtual environments
---------------------------------
MRT1 and MRT2 have different, and partially incompatible, dependency
stacks (MRT1 needs t5x/partitioning; MRT2 does not, and uses a
different `magenta_rt.jax.system` module). This file supports both,
but you still need to *run* it from whichever virtualenv has the
dependencies for the version you select in the GUI. The other
backend's imports are deferred (only attempted when you actually pick
that version and click "Load Model"), so having only one venv's
packages installed is fine as long as you only ever select the
matching version in that venv. MRT2-Torch runs under Transformers
and needs its own suitable virtualenv as well.

Resuming after a crash
-----------------------
Every survey run writes a small progress file, ``.survey_progress.json``,
into the chosen output directory, recording each job's parameters and
whether it finished successfully. If you click "Run Survey" again with
the exact same configuration and output directory, you'll be offered
the choice to resume (skipping jobs already marked done) rather than
starting over.

Skipping already-rendered files
--------------------------------
Independent of resume, if "Skip jobs whose output file already exists"
is checked, any job whose computed output filename is already present
in the output directory is skipped without re-running the model. This
matters when you widen an existing sweep and re-run it rather than
resuming an interrupted run.

CSV manifest
------------
At the end of every run, and on demand via the "Export CSV" button, a
flat, timestamped ``survey_manifest_YYYYMMDD_HHMMSS.csv`` is written
next to the audio files, one
row per job, so results can be sorted/filtered in a spreadsheet.

Global scale factor
--------------------
"Zero-out" is a simple, blunt intervention (multiply the whole style
embedding by 0). "Global scale" generalizes this into a full
Fixed/List/Range sweep over a multiplier applied to the *entire*
embedding before any per-dimension skew is added. A factor of 0 is
equivalent to zero-out; negative factors flip the embedding's
polarity; factors between 0 and 1 attenuate it; factors above 1
amplify it. Zero-out and global scale are independent controls, but
zero-out (if checked True for a given job) takes precedence. Output
filenames reflect this unification too: an _x{value} suffix (e.g.
_x0.5), with zero-out shown as _x0 and the default (1.0, no effect)
omitted entirely.

Prompt interpolation / extrapolation
--------------------------------------
Optionally embed a second "Prompt B" and blend it with the primary
Text Prompt using ``style = (1 - alpha) * emb_A + alpha * emb_B``.
Alpha is a full Fixed/List/Range sweep and is not restricted to
[0, 1]: values outside that range extrapolate past B (or away from
it), which can be used to "caricature" whatever distinguishes prompt A
from prompt B.

Usage
-----
    python magenta_survey.py
"""

import os
import re
import csv
import sys
import time
import json
import queue
import hashlib
import threading
import traceback
import itertools
import dataclasses
from datetime import datetime
from dataclasses import dataclass, field
from typing import List, Optional, Tuple, Callable, Any

import numpy as np

import tkinter as tk
from tkinter import ttk, filedialog, scrolledtext, messagebox


# =====================================================================
# Shared helpers (version-independent)
# =====================================================================

def intervene(embedding: np.ndarray, additions, zero_out, chunk_idx: int,
              global_scale: float = 1.0) -> np.ndarray:
    """Apply a global scale and skew(s) to a style embedding.

    Order of operations: zero-out (if set) or global scale is applied
    to the whole embedding first; per-dimension skews are added after.
    zero_out takes precedence over global_scale when both are set,
    since zero_out is just the global_scale=0 special case.
    """
    emb = embedding.copy()
    if zero_out == 1:
        emb *= 0
    elif global_scale != 1.0:
        emb *= global_scale
    for entry in additions:
        emb[entry[0]] += entry[1]
    return emb


def resolve_style_source(model, source) -> np.ndarray:
    """Resolve a style source into a raw embedding. If source is already a
    numpy array (e.g. loaded from a CSV via load_style_csv_embedding()),
    it's used directly, bypassing model.embed_style() entirely — this is
    the "pass in a precomputed embedding directly" path from the user's
    own continuer.py. Otherwise (text, an audio.Waveform, or — for
    MRT2-Torch's _ProcessorStyleAdapter — a (samples, sample_rate) tuple
    from load_style_audio_slice_mrt2torch()), it's embedded via
    model.embed_style() as before.
    """
    if isinstance(source, np.ndarray):
        return source.astype(np.float32)
    return model.embed_style(source)


def compute_style_embedding(model, prompt_a, prompt_b,
                             alpha: float, interpolate: bool) -> np.ndarray:
    """Embed prompt_a, and optionally blend with prompt_b:
        style = (1 - alpha) * emb_a + alpha * emb_b
    alpha is not restricted to [0, 1]; values outside that range
    extrapolate past prompt_b or away from it. prompt_a/prompt_b may each
    be text, an audio.Waveform, a (samples, sample_rate) tuple (MRT2-Torch),
    or a raw embedding (numpy array) — see resolve_style_source(). Works
    for MRT1's, MRT2's (JAX), and MRT2-Torch's (via _ProcessorStyleAdapter)
    embed_style(), which all share the same (text_or_audio, ...) shape.
    """
    emb_a = resolve_style_source(model, prompt_a)
    if not interpolate:
        return emb_a
    emb_b = resolve_style_source(model, prompt_b if prompt_b else "")
    return (1.0 - alpha) * emb_a + alpha * emb_b


def generate_values(mode: str, val_type: type, fixed=None, list_str: str = "",
                     range_start=None, range_end=None, range_step=None,
                     allow_empty_fixed: bool = False) -> list:
    """Turn a (mode, params) spec into a concrete list of values.

    mode: 'fixed' | 'list' | 'range'
    val_type: int, float, or str
    allow_empty_fixed: if True, an empty Fixed value is allowed (yields
        a single empty-string value) instead of raising. Used for the
        Text prompt fields, where "" is a legitimate, meaningful value.
    """
    if mode == "fixed":
        if fixed is None:
            raise ValueError("Fixed value is empty.")
        if str(fixed).strip() == "" and not allow_empty_fixed:
            raise ValueError("Fixed value is empty.")
        return [val_type(fixed)]

    if mode == "list":
        items = [x.strip() for x in list_str.split(",") if x.strip() != ""]
        if not items:
            raise ValueError("List is empty.")
        return [val_type(x) for x in items]

    if mode == "range":
        if range_start is None or range_end is None or range_step is None:
            raise ValueError("Range requires start, end, and step.")
        start, end, step = float(range_start), float(range_end), float(range_step)
        if step == 0:
            raise ValueError("Range step cannot be 0.")
        if (end - start) * step < 0:
            raise ValueError("Step sign doesn't move from start toward end.")
        n = int(round(abs(end - start) / abs(step))) + 1
        values = []
        for i in range(n):
            v = start + i * step
            # avoid float drift past the requested end
            if (step > 0 and v > end + 1e-9) or (step < 0 and v < end - 1e-9):
                break
            values.append(int(round(v)) if val_type is int else round(v, 10))
        return [val_type(v) for v in values]

    raise ValueError(f"Unknown sweep mode: {mode}")


def build_output_path(skews, text_prompt, temperature, topk, guidance, seed,
                       num_chunks, crossfade, zero_out, variant, deterministic,
                       version_tag: str, cfg_notes: float = 1.0,
                       cfg_drums: float = 1.0, global_scale: float = 1.0,
                       interpolate: bool = False, prompt_b: Optional[str] = None,
                       alpha: float = 0.0, midi_name: Optional[str] = None,
                       midi_use_free_token: bool = False,
                       start_name: Optional[str] = None,
                       start_mode: Optional[str] = None,
                       start_time: float = 0.0,
                       start_duration: Optional[float] = None,
                       style_audio_name: Optional[str] = None,
                       style_audio_mode: Optional[str] = None,
                       style_audio_time: float = 0.0,
                       style_audio_duration: Optional[float] = None,
                       style_audio_source_type: str = "audio") -> str:
    """Same naming convention as the original MRT1/MRT2 scripts. No leading
    version-tag prefix: MRT1's variant labels ('large'/'base') already
    differ textually from MRT2/MRT2-Torch's ('mrt2_base'/'mrt2_small'), so
    the trailing variant alone prevents MRT1-vs-MRT2 collisions. MRT2 and
    MRT2-Torch *do* share variant labels, so MRT2-Torch gets a lightweight
    '_torch' suffix instead of a full prefix, so files from both versions
    with otherwise-identical settings still sort together by skew/prompt.

    zero_out and global_scale are unified into a single _x{value} token:
    zero_out is equivalent to (and takes precedence over) a scale of 0, so
    it's shown as _x0; global_scale shows as _x{value} when not 1.0 (the
    default, shown as nothing). When zero_out is set, the text prompt (and
    any interpolation settings) have no effect on the audio, so they're
    left out of the filename entirely — same treatment as an empty prompt.
    style_audio_name (if set) substitutes for text_prompt in that same
    "prompt slot" — it's an alternate *source* for the same style channel,
    not an independent one, so it's suppressed under zero_out exactly like
    a text prompt would be. A CSV-imported embedding has no time-window
    concept, so it's shown as just styleaudio-{name} with no mode/time
    suffix; an audio-derived one shows styleaudio-{name}-{mode}. midi_name
    and start_name (if any) are included regardless of zero_out, since
    MIDI notes/drums conditioning and the starting-point audio context are
    both independent channels from the style embedding that
    zero_out/global_scale/interpolation affect. The free-token choice is
    recorded too (only when midi_name is set), so runs with and without it
    don't collide under Skip-existing.

    start_duration and style_audio_duration are only meaningful for
    MRT2-Torch (MRT1's window is a fixed 10s, so callers always pass None
    for it there — omitted from the filename, so existing MRT1 filenames
    are unaffected) and are shown as a -d{value} suffix whenever set,
    unconditionally rather than only when non-default: unlike cfg_notes/
    cfg_drums/global_scale (secondary tuning knobs, omitted at their
    default to keep the common case readable), duration directly
    determines how much of the source audio actually gets used, so two
    jobs differing only in duration need genuinely different filenames —
    otherwise the second run's real, distinct output would be silently
    treated as a duplicate of the first under Skip-existing.
    """
    out = ""
    for skew in skews:
        skewstring = str(skew[1]) if skew[1] < 0 else "+" + str(skew[1])
        if skew[1] != 0:
            out += f"{skew[0]}{skewstring}_"

    if style_audio_name:
        if style_audio_source_type == "csv":
            prompt_a_display = f"styleaudio-{style_audio_name}"
        else:
            mode_token = {"head": "head", "tail": "tail"}.get(
                style_audio_mode, f"t{style_audio_time}")
            if style_audio_duration is not None:
                mode_token += f"-d{style_audio_duration}"
            prompt_a_display = f"styleaudio-{style_audio_name}-{mode_token}"
    else:
        prompt_a_display = text_prompt

    if zero_out == 1:
        pass  # represented by the _x0 suffix below instead of a text marker
    elif interpolate:
        prompt_a_str = prompt_a_display if prompt_a_display else "empty"
        prompt_b_str = prompt_b if prompt_b else "empty"
        out += f"{prompt_a_str}_x_{prompt_b_str}_a{alpha}"
    else:
        out += prompt_a_display

    if midi_name:
        out += f"_midi-{midi_name}"
        if midi_use_free_token:
            out += "_free"

    if start_name:
        mode_token = {"head": "head", "tail": "tail"}.get(start_mode, f"t{start_time}")
        if start_duration is not None:
            mode_token += f"-d{start_duration}"
        out += f"_start-{start_name}-{mode_token}"

    out += f"_t{temperature}_k{topk}_g{guidance}_s{seed}_n{num_chunks}"
    if crossfade is not None and crossfade != 4:
        out += f"_f{crossfade}"
    if cfg_notes != 1.0:
        out += f"_cn{cfg_notes}"
    if cfg_drums != 1.0:
        out += f"_cd{cfg_drums}"
    if zero_out == 1:
        out += "_x0"
    elif global_scale != 1.0:
        out += f"_x{global_scale}"
    out += f"_{variant}"
    if version_tag == "MRT2-Torch":
        out += "_torch"
    if not deterministic:
        out += "_ND"
    out += ".wav"
    return out


_SKEW_TOKEN_RE = re.compile(r'^\s*(\d+)\s*([+-]\d+(?:\.\d+)?)\s*$')


def parse_skew_list(text: str) -> List[list]:
    """Parse a comma-separated multi-skew spec like
    '256+7, 573-12, 610+0.5, 644-0.25' into a list of [dimension, magnitude]
    pairs. This is deliberately separate from the single Dimension/Magnitude
    sweep controls above, so the two can be used independently or together.
    """
    tokens = [t for t in text.split(",") if t.strip() != ""]
    if not tokens:
        raise ValueError("Multi-skew list is empty.")
    pairs = []
    for tok in tokens:
        m = _SKEW_TOKEN_RE.match(tok)
        if not m:
            raise ValueError(
                f"Couldn't parse skew entry {tok.strip()!r}. Expected a form like "
                f"'256+7' or '573-12' (dimension immediately followed by a "
                f"signed magnitude)."
            )
        dim = int(m.group(1))
        mag = float(m.group(2))
        pairs.append([dim, mag])
    return pairs


def build_multi_skew_groups(pairs: List[list], mode: str, n: Optional[int] = None) -> List[list]:
    """Build the list of skew-groups to sweep over from a parsed multi-skew
    list, given the chosen combination mode:

      'concurrent' - a single group containing every parsed skew, applied
                     together in every job.
      'groups'     - every combination of exactly n skews from the list,
                     skipping any combination that would apply more than
                     one skew to the same embedding dimension.
    """
    if mode == "concurrent":
        return [[list(p) for p in pairs]]

    if mode == "groups":
        if n is None or n < 1:
            raise ValueError("Group size (n) must be a positive integer.")
        if n > len(pairs):
            raise ValueError(
                f"Group size (n={n}) is larger than the number of skew entries ({len(pairs)})."
            )
        groups = []
        for combo in itertools.combinations(pairs, n):
            dims = [d for d, _ in combo]
            if len(dims) != len(set(dims)):
                continue  # skip combos that would skew the same dimension twice
            groups.append([list(p) for p in combo])
        if not groups:
            raise ValueError(
                "No valid combinations of that group size (every combination would "
                "apply more than one skew to the same dimension)."
            )
        return groups

    raise ValueError(f"Unknown multi-skew mode: {mode}")


# =====================================================================
# MIDI conditioning (MRT2 only)
# =====================================================================
# Adapted from the user-supplied midi_to_mrt2.py. MRT2's generate() only
# accepts a single frame of notes/drums conditioning at a time, so MIDI-
# conditioned jobs use a frame-by-frame loop (frames=1, state threaded
# through) rather than the N-frame-per-call loop used otherwise. The
# style embedding (text prompt, skew, global scale, zero-out,
# interpolation) is an independent conditioning channel and is computed
# once per job exactly as in the non-MIDI path; only the notes/drums
# conditioning is frame-by-frame.

MIDI_FRAME_RATE = 25  # Hz, 40ms per frame — matches SpectroStream

MIDI_NOTE_MASKED = -1
MIDI_NOTE_OFF = 0
MIDI_NOTE_CONTINUATION = 1
MIDI_NOTE_ONSET = 2
MIDI_NOTE_FREE = 3  # model decides onset vs. continuation; looser sync

MIDI_DRUM_MASKED = -1
MIDI_DRUM_OFF = 0
MIDI_DRUM_ON = 1


def midi_to_frames(midi_path: str, duration: Optional[float] = None,
                    start_time: float = 0.0, onset_window_frames: int = 1,
                    use_free_token: bool = False) -> Tuple[List[list], List[list]]:
    """Convert a MIDI file to per-frame notes/drums conditioning lists for
    MagentaRT2System.generate(). Returns (frames_notes, frames_drums), each
    a list of num_frames entries (128 ints per frame for notes, 1 int per
    frame for drums).
    """
    try:
        import pretty_midi
    except ImportError as e:
        raise ImportError(
            "MIDI conditioning requires the 'pretty_midi' package. Install it "
            "with 'pip install pretty_midi' in this backend's virtualenv."
        ) from e

    pm = pretty_midi.PrettyMIDI(midi_path)
    end_time = (start_time + duration) if duration is not None else pm.get_end_time()
    num_frames = int(np.ceil((end_time - start_time) * MIDI_FRAME_RATE))
    if num_frames <= 0:
        raise ValueError(
            f"Computed 0 frames for {midi_path!r} — check duration/start_time."
        )

    notes_array = np.zeros((num_frames, 128), dtype=np.int32)
    drums_array = np.zeros((num_frames, 1), dtype=np.int32)
    sustain_token = MIDI_NOTE_FREE if use_free_token else MIDI_NOTE_CONTINUATION

    for instrument in pm.instruments:
        for note in instrument.notes:
            note_start = note.start - start_time
            note_end = note.end - start_time
            if note_end <= 0 or note_start >= (end_time - start_time):
                continue
            start_frame = max(0, int(note_start * MIDI_FRAME_RATE))
            end_frame = min(num_frames, int(np.ceil(note_end * MIDI_FRAME_RATE)))
            if instrument.is_drum:
                drums_array[start_frame:end_frame, 0] = MIDI_DRUM_ON
            else:
                pitch = note.pitch
                if not (0 <= pitch < 128):
                    continue
                onset_end = min(end_frame, start_frame + onset_window_frames)
                notes_array[start_frame:onset_end, pitch] = MIDI_NOTE_ONSET
                if onset_end < end_frame:
                    notes_array[onset_end:end_frame, pitch] = sustain_token

    return notes_array.tolist(), drums_array.tolist()


def list_files_with_extensions(path: str, mode: str, extensions: Tuple[str, ...],
                                kind: str = "file") -> List[str]:
    """Resolve a configured file source (single file or folder) into a
    concrete, ordered list of paths matching the given extensions — one
    sweep value per file when mode == 'folder'. Shared by the MIDI, audio,
    and CSV file-listing helpers below.
    """
    path = (path or "").strip()
    if not path:
        raise ValueError(f"{kind.capitalize()} path is empty. Choose a {kind} or a folder.")

    if mode == "single":
        if not os.path.isfile(path):
            raise ValueError(f"{kind.capitalize()} not found: {path}")
        if not path.lower().endswith(extensions):
            raise ValueError(f"Not a recognized {kind}: {path}")
        return [path]

    if mode == "folder":
        if not os.path.isdir(path):
            raise ValueError(f"Folder not found: {path}")
        files = sorted(
            os.path.join(path, f) for f in os.listdir(path)
            if f.lower().endswith(extensions)
        )
        if not files:
            raise ValueError(f"No recognized {kind}s found in folder: {path}")
        return files

    raise ValueError(f"Unknown source mode: {mode!r}")


def list_midi_files(path: str, mode: str) -> List[str]:
    """Resolve a configured MIDI source (single file or folder) into a
    concrete, ordered list of .mid/.midi file paths — one sweep value per
    file when mode == 'folder'.
    """
    return list_files_with_extensions(path, mode, (".mid", ".midi"), kind="MIDI file")


def parse_duration_string(text: str) -> Optional[float]:
    """Parse the Duration field: '' or 'full' -> None (whole file),
    otherwise a number of seconds."""
    text = (text or "").strip()
    if text == "" or text.lower() == "full":
        return None
    try:
        return float(text)
    except ValueError:
        raise ValueError(f"Duration must be a number of seconds or 'full', got {text!r}.")


# Versions that share the MRT2-style feature set (cfg_notes/cfg_drums, MIDI
# conditioning, no crossfade): the original JAX MRT2 and the PyTorch/
# transformers port. MRT1 is the only version that behaves differently.
MRT2_LIKE_VERSIONS = {"MRT2", "MRT2-Torch"}


# =====================================================================
# Starting point (MRT1 and MRT2-Torch)
# =====================================================================
# MRT1: seeds the rolling audio context (state.context_tokens) from a slice
# of an existing audio file, so generation continues from that point rather
# than from silence — the same technique demonstrated in the user's own
# continuer.py / magenta_start_encoder.py scripts. Confirmed against the
# real magenta_rt (v1) source: context_tokens is a fixed-size
# (context_length_frames, decoder_codec_rvq_depth) int32 array — 250
# frames (10s @ 25Hz) x 16 RVQ channels for both the 'large' and 'base'
# checkpoints — ordered oldest-to-newest, with -1 marking
# masked/no-context positions. MRT2-Torch: seeds the model's KV cache via
# prefill_f() (magenta_rt/torch/modeling_magenta_rt2.py, community PyTorch
# port), teacher-forcing real SpectroStream tokens through the temporal
# transformer before generation starts — confirmed working via a
# standalone research script (mrt2_torch_prefill_probe.py) before being
# built into this tool; see encode_start_point_tokens_mrt2torch() below.
# There is still no known equivalent on the original JAX MRT2 backend.

AUDIO_FILE_EXTENSIONS = (".wav", ".mp3", ".flac", ".ogg", ".aiff", ".aif", ".m4a")

# Internal mode keys <-> GUI display labels for the Starting Point dropdown.
START_POINT_MODE_LABELS = {
    "head": "Start of source",
    "tail": "End of source",
    "attime": "At custom time",
}
START_POINT_MODE_VALUES = {v: k for k, v in START_POINT_MODE_LABELS.items()}


def list_audio_files(path: str, mode: str) -> List[str]:
    """Resolve a configured audio source (single file or folder) into a
    concrete, ordered list of audio file paths — one sweep value per file
    when mode == 'folder'."""
    return list_files_with_extensions(path, mode, AUDIO_FILE_EXTENSIONS, kind="audio file")


def list_csv_files(path: str, mode: str) -> List[str]:
    """Resolve a configured CSV embedding source (single file or folder)
    into a concrete, ordered list of .csv file paths — one sweep value
    per file when mode == 'folder'."""
    return list_files_with_extensions(path, mode, (".csv",), kind="CSV file")


def load_style_csv_embedding(path: str) -> np.ndarray:
    """Load an arbitrary 768-value CSV file as a raw style embedding, fed
    directly into generation in place of model.embed_style() entirely —
    for externally computed or hand-crafted embeddings, the same "pass in
    a precomputed embedding directly" technique as the user's own
    continuer.py (np.load('megalovania_embedding.npy')), just from CSV
    instead of .npy. Accepts values laid out as a single row, a single
    column, or a full grid; non-numeric cells (e.g. a header row) are
    skipped automatically. Raises if the total count of numeric values
    found isn't exactly 768 (MusicCoCa's embedding dimensionality).
    """
    values = []
    with open(path, "r", newline="") as f:
        for row in csv.reader(f):
            for cell in row:
                cell = cell.strip()
                if not cell:
                    continue
                try:
                    values.append(float(cell))
                except ValueError:
                    continue  # skip header/non-numeric cells
    arr = np.asarray(values, dtype=np.float32)
    if arr.size != 768:
        raise ValueError(
            f"Expected exactly 768 numeric values in {path!r} for a style "
            f"embedding, found {arr.size}."
        )
    return arr


def compute_time_window(mode: str, custom_time: float, total_seconds: float,
                         window_length_seconds: float) -> Tuple[float, float]:
    """Shared head/tail/attime windowing logic, used by both the
    starting-point context-token encoder and the style-from-audio embedder
    — so a style embedding tethered to the starting point can compute the
    exact same window. Returns (window_start_s, window_end_s), both
    clamped to [0, total_seconds].
    """
    if mode == "head":
        window_start_s = 0.0
        window_end_s = min(window_length_seconds, total_seconds)
    elif mode == "tail":
        window_end_s = total_seconds
        window_start_s = max(0.0, window_end_s - window_length_seconds)
    elif mode == "attime":
        window_end_s = custom_time
        if window_end_s <= 0:
            raise ValueError(
                f"Custom time ({custom_time}s) is at or before the start of the "
                f"source audio."
            )
        if window_end_s > total_seconds:
            raise ValueError(
                f"Custom time ({custom_time}s) is beyond the source audio's length "
                f"({total_seconds:.2f}s)."
            )
        window_start_s = max(0.0, window_end_s - window_length_seconds)
    else:
        raise ValueError(f"Unknown windowing mode: {mode!r}")
    return window_start_s, window_end_s


def encode_start_point_tokens(model, source_path: str, mode: str,
                               custom_time: float) -> np.ndarray:
    """Encode a window of a source audio file into MRT1's context_tokens
    format: a (context_length_frames, decoder_codec_rvq_depth) int32 array,
    -1 = masked/no-context, oldest-to-newest. Dimensions are read from the
    live model's own config rather than hardcoded, in case a future
    checkpoint changes them.

      mode='head':   the first context_length_frames of the source.
      mode='tail':   the last context_length_frames of the source.
      mode='attime': the context_length_frames immediately preceding
                     custom_time (seconds) within the source.

    Only a small, bounded slice of the source is ever encoded — the target
    window plus a short margin on each side (clamped to the source's own
    bounds) — regardless of how long the source file is. Encoding an
    entire multi-minute source file in one forward pass was observed to
    exhaust memory and crash the whole process outright; the margin keeps
    any codec edge/boundary artifacts out of the region actually kept,
    without paying that cost. If the requested window (plus margin) still
    extends before the start of the source audio (a short source, or a
    custom_time near the start), the missing leading frames are left
    masked (-1) rather than erroring — the model simply gets less context
    to work with, same as its own default (fully unprimed) state.
    """
    from magenta_rt import audio as mrt_audio

    context_length_frames = model.config.context_length_frames
    rvq_depth = model.config.decoder_codec_rvq_depth
    frame_rate = model.config.codec_frame_rate
    context_length_seconds = context_length_frames / frame_rate
    margin_seconds = 2.0

    wav = mrt_audio.Waveform.from_file(source_path).as_stereo()
    total_seconds = wav.seconds
    if total_seconds <= 0:
        raise ValueError(f"No audio found in {source_path!r}.")

    # Work out the desired context window in TIME first, before encoding
    # anything, so we know exactly how much audio we actually need.
    window_start_s, window_end_s = compute_time_window(
        mode, custom_time, total_seconds, context_length_seconds)

    # Encode only the target window plus a short margin on each side
    # (clamped to the source's actual bounds) — never the whole file.
    encode_start_s = max(0.0, window_start_s - margin_seconds)
    encode_end_s = min(total_seconds, window_end_s + margin_seconds)
    start_sample = int(round(encode_start_s * wav.sample_rate))
    end_sample = int(round(encode_end_s * wav.sample_rate))
    clip = mrt_audio.Waveform(wav.samples[start_sample:end_sample], wav.sample_rate)

    tokens = np.asarray(model.codec.encode(clip))[:, :rvq_depth].astype(np.int32)

    # Trim the margin's tokens off both sides, keeping only the frames
    # corresponding to the actual target window.
    lead_in_frames = int(round((window_start_s - encode_start_s) * frame_rate))
    window_frames = int(round((window_end_s - window_start_s) * frame_rate))
    window_frames = max(0, min(window_frames, tokens.shape[0] - lead_in_frames))
    window = tokens[lead_in_frames:lead_in_frames + window_frames]

    out = np.full((context_length_frames, rvq_depth), -1, dtype=np.int32)
    if window.shape[0] > 0:
        out[context_length_frames - window.shape[0]:] = window
    return out


def load_style_audio_slice(model, source_path: str, mode: str, custom_time: float,
                            duration_seconds: Optional[float]):
    """Load a bounded slice of a source audio file as an audio.Waveform, for
    use as an audio-derived style embedding source. model.embed_style()
    accepts a Waveform interchangeably with text and pools it into a
    single embedding in the same 768-dim space — confirmed against the
    real MRT1 source: MusicCoCa.embed() dispatches on input type and both
    text and audio land in "a common embedding space" (its own docstring).
    compute_style_embedding() therefore needs no changes at all to accept
    this in place of a text prompt.

    Only a bounded slice is ever loaded/embedded — never the whole file —
    since the underlying embed_batch_audio() batches every hop-window
    across its *entire* input into one forward pass, which hits the same
    unbounded-memory crash risk as encoding a whole file for the starting
    point did.

    duration_seconds=None resolves to MRT1's own context length (10s),
    matching the starting point's window length — used when tethering.
    """
    from magenta_rt import audio as mrt_audio

    if duration_seconds is None:
        duration_seconds = model.config.context_length_frames / model.config.codec_frame_rate

    wav = mrt_audio.Waveform.from_file(source_path).as_stereo()
    total_seconds = wav.seconds
    if total_seconds <= 0:
        raise ValueError(f"No audio found in {source_path!r}.")

    window_start_s, window_end_s = compute_time_window(
        mode, custom_time, total_seconds, duration_seconds)
    start_sample = int(round(window_start_s * wav.sample_rate))
    end_sample = int(round(window_end_s * wav.sample_rate))
    if end_sample <= start_sample:
        raise ValueError(
            "Computed an empty style-audio window; check the source audio and settings."
        )
    return mrt_audio.Waveform(wav.samples[start_sample:end_sample], wav.sample_rate)


def _to_numpy(x) -> np.ndarray:
    """Coerce a numpy array or torch tensor to a numpy array, via duck typing
    so this file never needs a hard `import torch` at module scope."""
    if hasattr(x, "detach"):
        x = x.detach()
    if hasattr(x, "cpu"):
        x = x.cpu()
    if hasattr(x, "numpy"):
        x = x.numpy()
    return np.asarray(x)


def _to_numpy_embedding(x) -> np.ndarray:
    """Coerce an embedding-like object to a flat float32 1D numpy array."""
    return _to_numpy(x).reshape(-1).astype(np.float32)


def _to_int_tokens(x) -> np.ndarray:
    """Coerce a style-token object to a flat int64 numpy array (the form
    MRT2-Torch's generate() expects for pre-tokenized style input)."""
    return _to_numpy(x).reshape(-1).astype(np.int64)


def _to_numpy_wav(x) -> np.ndarray:
    """Coerce a generated audio chunk to a float32 [samples, channels]
    numpy array, squeezing a leading batch dimension if present."""
    arr = _to_numpy(x).astype(np.float32)
    if arr.ndim == 3 and arr.shape[0] == 1:
        arr = arr[0]
    return arr


class _ProcessorStyleAdapter:
    """Wraps an MRT2-Torch model's `.processor` so the shared
    compute_style_embedding() helper (written against the JAX
    embed_style() interface) can be reused unchanged. Forwards whatever
    it's given straight to processor.embed(), which itself dispatches on
    type: str -> text tower; a (samples, sample_rate) tuple (see
    load_style_audio_slice_mrt2torch()) -> audio tower.
    """

    def __init__(self, processor):
        self._processor = processor

    def embed_style(self, prompt) -> np.ndarray:
        return _to_numpy_embedding(self._processor.embed(prompt))


# =====================================================================
# Backend abstraction
# =====================================================================

class Backend:
    """Common interface implemented by MRT1Backend and MRT2Backend."""

    name = "base"

    def __init__(self, log: Callable[[str], None]):
        self.log = log
        self.model = None
        self.variant = None
        self.deterministic = True

    def load(self, variant: str, deterministic: bool):
        raise NotImplementedError

    def run_job(self, skews, text_prompt, temperature, topk, guidance, seed,
                num_chunks, crossfade, zero_out, cfg_notes, cfg_drums,
                global_scale, prompt_b, alpha, interpolate,
                midi_path, midi_duration, midi_start_time, midi_onset_window,
                midi_use_free_token, start_point_path, start_point_mode,
                start_point_time, start_point_duration, style_audio_path, style_audio_mode,
                style_audio_time, style_audio_duration, style_audio_source_type,
                extra) -> Tuple[Any, float, int]:
        """Runs one job end-to-end and returns (audio_obj, seconds, sample_rate)."""
        raise NotImplementedError

    def write(self, audio_obj, path: str):
        audio_obj.write(path)


class MRT1Backend(Backend):
    name = "MRT1"
    SIZES = ["large", "base"]
    DEFAULT_TEMPERATURE = 1.1
    DEFAULT_GUIDANCE = 5.0

    def load(self, variant: str, deterministic: bool):
        self.variant = variant
        self.deterministic = deterministic

        os.environ["JAX_PLATFORM_NAME"] = "gpu"
        os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
        os.environ["XLA_PYTHON_CLIENT_MEM_FRACTION"] = "0.85"
        os.environ["TF_GPU_ALLOCATOR"] = "cuda_malloc_async"
        os.environ["XLA_FLAGS"] = "--xla_force_host_platform_device_count=1"
        os.environ["JAX_DISABLE_JIT"] = "0"
        if deterministic:
            os.environ["XLA_FLAGS"] = "--xla_gpu_deterministic_ops=true"
            os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "true"
            os.environ["XLA_PYTHON_CLIENT_MEM_FRACTION"] = "0.9"
            os.environ["JAX_COMPILATION_CACHE_DIR"] = "/home/pfeas/.jax_cache"

        try:
            import jax
            import t5x.partitioning as partitioning
            from magenta_rt import system, audio
            from jax.sharding import Mesh
        except ImportError as e:
            raise ImportError(
                "Failed to import MRT1 dependencies (magenta_rt / t5x). "
                "Make sure you're running this in the MRT1 virtualenv."
            ) from e

        self._jax = jax
        self._audio = audio

        devices = np.array(jax.devices())
        mesh = Mesh(devices.reshape((1, 1)), ("data", "model"))
        partitioning.default_mesh = lambda *args, **kwargs: mesh
        jax.config.update("jax_default_prng_impl", "rbg")

        self.log(f"[MRT1] Loading model (variant={variant})...")
        self.model = system.MagentaRT(tag=variant)
        self.model.warm_start()
        dummy_emb = self.model.embed_style("warmup")
        dummy_state = self.model.init_state()
        _, _ = self.model.generate_chunk(state=dummy_state, style=dummy_emb, seed=0)
        self.log("[MRT1] Model ready.")

    def run_job(self, skews, text_prompt, temperature, topk, guidance, seed,
                num_chunks, crossfade, zero_out, cfg_notes, cfg_drums,
                global_scale, prompt_b, alpha, interpolate,
                midi_path, midi_duration, midi_start_time, midi_onset_window,
                midi_use_free_token, start_point_path, start_point_mode,
                start_point_time, start_point_duration, style_audio_path, style_audio_mode,
                style_audio_time, style_audio_duration, style_audio_source_type,
                extra):
        # cfg_notes / cfg_drums / MIDI conditioning are MRT2-only concepts
        # (no equivalent conditioning API exists in MRT1); accepted here for
        # a uniform interface. MIDI conditioning should never reach this
        # backend in practice (build_job_list refuses to combine it with
        # MRT1), but guard clearly in case run_job is ever called directly.
        if midi_path:
            raise ValueError(
                "MIDI conditioning is only supported by MRT2/MRT2-Torch, but this "
                "job was routed to the MRT1 backend."
            )
        model = self.model
        crossfade_length = crossfade * 0.04
        model._config = dataclasses.replace(model.config, crossfade_length=crossfade_length)
        model.init_state()

        # model.embed_style() accepts a Waveform interchangeably with text
        # (confirmed against the real MRT1 source — both land in the same
        # 768-dim joint space), and compute_style_embedding() also accepts
        # a raw embedding array directly (bypassing embed_style() entirely,
        # for an imported CSV embedding) — so no changes are needed there
        # to accept either kind of source in place of the text prompt here.
        prompt_a_source = text_prompt
        if style_audio_path:
            if style_audio_source_type == "csv":
                prompt_a_source = load_style_csv_embedding(style_audio_path)
            else:
                prompt_a_source = load_style_audio_slice(
                    model, style_audio_path, style_audio_mode, style_audio_time,
                    style_audio_duration,
                )

        rng = np.random.default_rng(seed)
        style_emb = compute_style_embedding(model, prompt_a_source, prompt_b, alpha, interpolate)
        state = model.init_state()

        if start_point_path:
            # Seed the rolling audio context from a slice of the source file,
            # so generation continues from that point instead of silence.
            # This only touches the initial state, before the chunk loop —
            # style/skew/scale/zero-out/interpolation all still apply
            # per-chunk exactly as they do without a starting point, since
            # context audio and style conditioning are independent channels.
            state.context_tokens = encode_start_point_tokens(
                model, start_point_path, start_point_mode, start_point_time
            )

        chunks = []
        for i in range(num_chunks):
            modified_emb = intervene(style_emb, skews, zero_out, i, global_scale=global_scale)
            chunk_seed = int(rng.integers(0, 2**31))
            waveform, state = model.generate_chunk(
                state=state,
                style=modified_emb,
                seed=chunk_seed,
                temperature=temperature,
                topk=topk,
                guidance_weight=guidance,
            )
            chunks.append(waveform)

        full_audio = self._audio.concatenate(chunks)
        return full_audio, full_audio.seconds, full_audio.sample_rate


class MRT2Backend(Backend):
    name = "MRT2"
    SIZES = ["mrt2_base", "mrt2_small"]
    FRAMES_PER_CHUNK_DEFAULT = 50  # 25 frames = 1s at 48kHz -> 50 frames = 2s
    DEFAULT_TEMPERATURE = 1.3
    DEFAULT_GUIDANCE = 3.0

    def load(self, variant: str, deterministic: bool):
        self.variant = variant
        self.deterministic = deterministic

        os.environ["JAX_PLATFORM_NAME"] = "gpu"
        os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
        os.environ["XLA_PYTHON_CLIENT_MEM_FRACTION"] = "0.85"
        os.environ["TF_GPU_ALLOCATOR"] = "cuda_malloc_async"
        os.environ["XLA_FLAGS"] = "--xla_force_host_platform_device_count=1"
        os.environ["JAX_DISABLE_JIT"] = "0"
        if deterministic:
            os.environ["XLA_FLAGS"] = "--xla_gpu_deterministic_ops=true"
            os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "true"
            os.environ["XLA_PYTHON_CLIENT_MEM_FRACTION"] = "0.9"
            os.environ["JAX_COMPILATION_CACHE_DIR"] = "/home/pfeas/.jax_cache"

        try:
            import jax
            from magenta_rt.jax import system
            from magenta_rt import audio, paths
            from huggingface_hub import snapshot_download
        except ImportError as e:
            raise ImportError(
                "Failed to import MRT2 dependencies (magenta_rt.jax / huggingface_hub). "
                "Make sure you're running this in the MRT2 virtualenv."
            ) from e

        self._jax = jax
        self._audio = audio

        checkpoint = paths.checkpoints_dir() / f"{variant}.safetensors"
        musiccoca = paths.musiccoca_dir() / "spm.model"
        if not checkpoint.exists() or not musiccoca.exists():
            self.log("[MRT2] Model files not found — downloading from Hugging Face...")
            snapshot_download(
                repo_id="google/magenta-realtime-2",
                local_dir=str(paths.magenta_home()),
            )
            self.log("[MRT2] Download complete.")
        else:
            self.log("[MRT2] Model files found.")

        jax.config.update("jax_default_prng_impl", "rbg")

        class SeededMagentaRT2System(system.MagentaRT2System):
            """MagentaRT2System with an explicit seed for reproducible variation."""

            def __init__(self, size='mrt2_base', seed=0, temperature=1.3, top_k=40,
                         cfg_musiccoca=3.0, cfg_notes=1.0, cfg_drums=1.0,
                         style_model=None, checkpoint=None):
                self._rng_seed = seed
                super().__init__(
                    size=size, style_model=style_model, checkpoint=checkpoint,
                    temperature=temperature, top_k=top_k,
                    cfg_musiccoca=cfg_musiccoca, cfg_notes=cfg_notes,
                    cfg_drums=cfg_drums,
                )

            def _compile(self):
                if self._jit_streaming_step is not None:
                    return
                import functools
                import jax.numpy as jnp

                batch_size = 1
                input_channel_spec = jax.ShapeDtypeStruct([self._num_channels], jnp.int32)
                rngs = {
                    'params': jax.random.PRNGKey(42),
                    'random': jax.random.PRNGKey(self._rng_seed),
                }

                @jax.jit
                def _init_state(params, constants):
                    return self._sampler.apply(
                        params, batch_size, input_channel_spec,
                        constants=constants, training=False, rngs=rngs,
                        method=self._sampler.get_initial_state,
                    )

                @functools.partial(jax.jit, donate_argnums=(3,))
                def _streaming_step(params, x, constants, state):
                    return self._sampler.apply(
                        params, x=x, state=state, constants=constants,
                        training=False, rngs=rngs,
                        method=self._sampler.step_with_emits,
                    )

                self._jit_init_state = _init_state

                t0 = time.time()
                dummy_style = [1] * self._num_musiccoca_tokens
                dummy_notes = [-1] * self._num_notes
                dummy_drums = [-1] * self._drum_tokens
                dummy_cfg = [-1] * self._cfg_tokens
                block, constants = self._build_conditioning(
                    dummy_style, dummy_notes, dummy_drums, dummy_cfg
                )
                init_constants = {}
                state = self._jit_init_state(self._params, init_constants)
                self._jit_streaming_step = _streaming_step.lower(
                    self._params, block, constants, state
                ).compile()
                self._compile_time = time.time() - t0

            def reseed(self, seed):
                self._rng_seed = seed
                self._jit_streaming_step = None
                self._jit_init_state = None
                self._compile()

        self._SeededMagentaRT2System = SeededMagentaRT2System

        self.log(f"[MRT2] Loading model (variant={variant}) — compiling on first run...")
        self.model = SeededMagentaRT2System(
            size=variant, seed=0, temperature=1.3, top_k=40,
            cfg_musiccoca=3.0, cfg_notes=1.0, cfg_drums=1.0,
        )
        self.current_seed = 0
        self.log("[MRT2] Model ready.")

    def run_job(self, skews, text_prompt, temperature, topk, guidance, seed,
                num_chunks, crossfade, zero_out, cfg_notes, cfg_drums,
                global_scale, prompt_b, alpha, interpolate,
                midi_path, midi_duration, midi_start_time, midi_onset_window,
                midi_use_free_token, start_point_path, start_point_mode,
                start_point_time, start_point_duration, style_audio_path, style_audio_mode,
                style_audio_time, style_audio_duration, style_audio_source_type,
                extra):
        # crossfade is unused in MRT2; retained in the job spec for filename parity.
        # cfg_notes / cfg_drums are CFG guidance weights on the notes/drums
        # conditioning below; they have no audible effect unless midi_path
        # is set, since there's otherwise no notes/drums input to guide.
        # Starting point works on MRT1 and MRT2-Torch (via prefill_f()) but
        # not this JAX backend — no public context-audio API exists here as
        # of this writing (the equivalent JAX-side mechanism, if any, is
        # unverified; see MaRTiNE's project notes). Style-from-audio DOES
        # work here though: MagentaRT2System.embed_style(text_or_audio:
        # str | Waveform) is a real, type-hinted, documented public method
        # sharing MRT1's own signature, backed by the same shared
        # MusicCoCa.embed() code — see load_style_audio_slice(). Neither
        # combination (start point / style-audio on this backend) should
        # ever reach here in practice (build_job_list already gates both),
        # but guard clearly in case run_job is ever called directly.
        if start_point_path:
            raise ValueError(
                "Starting point is supported by MRT1 and MRT2-Torch, but not "
                "this JAX-based MRT2 backend — switch version, or use "
                "MRT2-Torch instead."
            )
        model = self.model
        frames_per_chunk = int(extra.get("frames_per_chunk", self.FRAMES_PER_CHUNK_DEFAULT))

        if seed != 0 and seed != self.current_seed:
            self.log(f"[MRT2] Reseeding to {seed} (recompiling, ~30-60s)...")
            model.reseed(seed)
            self.current_seed = seed
        elif seed == 0 and self.current_seed != 0:
            self.log("[MRT2] Reseeding to 0 (recompiling, ~30-60s)...")
            model.reseed(0)
            self.current_seed = 0

        # style_audio_path may now be a CSV embedding (raw array, bypassing
        # embed_style() entirely) or a real audio-file source, embedded via
        # model.embed_style() the same way text is — see comments above.
        prompt_a_source = text_prompt
        if style_audio_path:
            if style_audio_source_type == "csv":
                prompt_a_source = load_style_csv_embedding(style_audio_path)
            else:
                prompt_a_source = load_style_audio_slice(
                    model, style_audio_path, style_audio_mode, style_audio_time,
                    style_audio_duration,
                )
        style_emb = compute_style_embedding(model, prompt_a_source, prompt_b, alpha, interpolate)
        # Skew/scale/zero-out are static per job (not chunk-varying), so the
        # modified embedding only needs to be computed once and reused for
        # every generate() call in the job, whichever path is taken below.
        modified_emb = intervene(style_emb, skews, zero_out, 0, global_scale=global_scale)

        if midi_path:
            # MIDI-conditioned path: generate() only accepts a single frame
            # of notes/drums at a time, so we must call it once per frame
            # (frames=1) with state threaded through, rather than in
            # num_chunks/frames_per_chunk batches. Clip length is dictated
            # by the MIDI data (or midi_duration) instead of num_chunks.
            frames_notes, frames_drums = midi_to_frames(
                midi_path, duration=midi_duration, start_time=midi_start_time,
                onset_window_frames=midi_onset_window, use_free_token=midi_use_free_token,
            )
            num_frames = len(frames_notes)
            self.log(f"[MRT2] MIDI: {os.path.basename(midi_path)} -> "
                     f"{num_frames} frames ({num_frames / MIDI_FRAME_RATE:.2f}s)")

            state = None
            chunks = []
            checkpoint_every = max(1, num_frames // 10)
            for i, (notes, drums) in enumerate(zip(frames_notes, frames_drums)):
                waveform, state = model.generate(
                    style=modified_emb,
                    notes=notes,
                    drums=drums,
                    state=state,
                    temperature=float(temperature),
                    top_k=topk,
                    cfg_musiccoca=float(guidance),
                    cfg_notes=float(cfg_notes),
                    cfg_drums=float(cfg_drums),
                    frames=1,
                )
                chunks.append(waveform)
                if (i + 1) % checkpoint_every == 0 or (i + 1) == num_frames:
                    self.log(f"[MRT2]   ...{i + 1}/{num_frames} frames generated")

            full_audio = self._audio.concatenate(chunks)
            return full_audio, full_audio.seconds, full_audio.sample_rate

        # Non-MIDI path: batches of frames_per_chunk frames per call, as before.
        state = None
        chunks = []
        for i in range(num_chunks):
            waveform, state = model.generate(
                style=modified_emb,
                state=state,
                temperature=float(temperature),
                top_k=topk,
                cfg_musiccoca=float(guidance),
                cfg_notes=float(cfg_notes),
                cfg_drums=float(cfg_drums),
                frames=frames_per_chunk,
            )
            chunks.append(waveform)

        full_audio = self._audio.concatenate(chunks)
        return full_audio, full_audio.seconds, full_audio.sample_rate


def _resolve_cached_spectrostream_module(model):
    """Return the exact `spectrostream` submodule `transformers` already
    downloaded/cached for this model via trust_remote_code — modeling_
    magenta_rt2.py imports it directly, so it's guaranteed present with no
    separate install, and guaranteed to match the loaded model's own code
    version. Only used for a handful of helper functions/constants the
    vendored SpectroStreamEncoder below depends on."""
    import sys
    import importlib

    modeling_module = sys.modules[type(model).__module__]
    package = modeling_module.__package__
    return importlib.import_module(package + ".spectrostream")


def _build_spectrostream_encoder_tools(ss):
    """Vendored from magenta_rt/torch/spectrostream_encoder.py (Apache 2.0,
    github.com/multimodalart/magenta-realtime-torch) — not part of the
    trust_remote_code payload (only training code upstream imports it), so
    it's reproduced here rather than requiring a separate package install.
    `ss` is the cached `spectrostream` module from
    _resolve_cached_spectrostream_module(), supplying the handful of
    helpers/constants this needs (STFT padding, activation, RATIOS, etc.).
    Returns (SpectroStreamEncoder class, rvq_encode, load_spectrostream_encoder).

    This is the same encoding path exercised (and confirmed working — a
    prefilled continuation is audibly influenced by the seed audio, unlike
    an unprefilled control) by the standalone research script
    mrt2_torch_prefill_probe.py that preceded this feature; see that
    script's docstring for the fuller provenance/caveats trail.
    """
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from safetensors import safe_open

    _semicausal_pad = ss._semicausal_pad
    _sym_freq_pad = ss._sym_freq_pad
    _hann_window = ss._hann_window
    elu = ss.elu
    RATIOS = ss.RATIOS
    CHANNEL_SPLITS = ss.CHANNEL_SPLITS
    FRAME_LENGTH = ss.FRAME_LENGTH
    FRAME_STEP = ss.FRAME_STEP
    FFT_LENGTH = ss.FFT_LENGTH

    def stft_forward(wav, frame_length=FRAME_LENGTH, frame_step=FRAME_STEP, fft_length=FFT_LENGTH):
        """wav [b,S,2] -> spectrogram NCHW [b,4,T,480] (reverse-causal STFT, keep_dc)."""
        b, S, C = wav.shape
        wavp = F.pad(wav, (0, 0, 0, frame_length - 1))  # reverse_causal: pad time right
        nf = (wavp.shape[1] - frame_length) // frame_step + 1
        idx = (torch.arange(frame_length, device=wav.device)[None, :]
               + torch.arange(nf, device=wav.device)[:, None] * frame_step)
        frames = wavp[:, idx, :]                          # [b,nf,frame_length,2]
        win = torch.from_numpy(_hann_window(frame_length)).to(wav.device, wav.dtype)
        frames = frames * win[None, None, :, None]
        spec = torch.fft.rfft(frames.float(), n=fft_length, dim=2)  # [b,nf,481,2] complex
        sf_ = torch.view_as_real(spec).reshape(b, nf, fft_length // 2 + 1, C * 2)  # bitcast
        sf_ = sf_[:, :, :-1, :]                           # keep_dc: drop Nyquist -> [b,nf,480,4]
        return sf_.permute(0, 3, 1, 2).contiguous()        # [b,4,T,480]

    class SpectroStreamEncoder(nn.Module):
        def __init__(self, weights: dict):
            super().__init__()
            self.w = nn.ParameterDict({k.replace("/", "__"): nn.Parameter(v, requires_grad=False)
                                       for k, v in weights.items()})

        def _g(self, name):
            return self.w[name.replace("/", "__")]

        def _conv(self, x, prefix, kh, kw, strides=(1, 1)):
            w = self._g(prefix + "/conv/kernel")
            bdat = self._g(prefix + "/conv/bias")
            pt = _semicausal_pad(kh, strides[0])
            pf = _sym_freq_pad(kw, strides[1])
            x = F.pad(x, (pf[0], pf[1], pt[0], pt[1]))
            return F.conv2d(x, w.permute(3, 2, 0, 1).to(x.dtype), bias=bdat.to(x.dtype), stride=strides)

        def _avgpool(self, x, strides):
            pt = _semicausal_pad(strides[0], strides[0])
            x = F.pad(x, (0, 0, pt[0], pt[1]))
            return F.avg_pool2d(x, kernel_size=strides, stride=strides)

        def _block(self, x, prefix, strides, kt):
            inp = x
            y = elu(x)
            y = self._conv(y, prefix + "/conv2d_3x3", 3, 3)
            y = elu(y)
            kh, kw = kt
            y = self._conv(y, prefix + "/conv2d_%dx%d_a" % (kh, kw), kh, kw, strides)
            sc = inp
            has_sc = (prefix + "/shortcut_layer/conv1x1/conv/kernel").replace("/", "__") in self.w
            if strides != (1, 1):
                sc = self._avgpool(sc, strides)
            if has_sc:
                w = self._g(prefix + "/shortcut_layer/conv1x1/conv/kernel")
                bdat = self._g(prefix + "/shortcut_layer/conv1x1/conv/bias")
                sc = F.conv2d(sc, w.permute(3, 2, 0, 1).to(sc.dtype), bias=bdat.to(sc.dtype))
            return y + sc

        def _bottleneck(self, x, prefix):
            inp = x
            y = elu(x)
            y = self._conv(y, prefix + "/conv2d_3x3", 3, 3)
            y = elu(y)
            y = self._conv(y, prefix + "/conv2d_3x3_a", 3, 3)
            return y + inp

        def _group_stack(self, x):
            x = self._conv(x, "base_conv_first", 7, 7)
            fwd = RATIOS
            for i in range(6):
                s = fwd[i]
                kt = (max(3, 2 * s[0]), max(3, 2 * s[1]))
                x = self._block(x, f"encoder_{i}", s, kt)
            return x

        def forward_features(self, wav):
            """wav [b,S,2] -> embeddings [b,T,256]."""
            x = stft_forward(wav)                         # [b,4,T,480]
            groups = torch.chunk(x, CHANNEL_SPLITS, dim=1)  # 2 x [b,2,T,480]
            outs = [self._group_stack(g) for g in groups]
            x = torch.cat(outs, dim=1)                    # concat -> [b,512,T,5]
            s = RATIOS[6]
            kt = (max(3, 2 * s[0]), max(3, 2 * s[1]))
            x = self._block(x, "encoder_6", s, kt)        # [b,256,T,5]
            x = self._bottleneck(x, "bottleneck")
            b, c, t, fbin = x.shape
            flat = x.permute(0, 2, 3, 1).reshape(b, t, fbin * c)  # jax flatten order (freq,channel)
            h = flat.permute(0, 2, 1).unsqueeze(-1)        # [b,1280,T,1]
            main = self._conv1x1(h, "output_convs/conv1x1_last")
            sc = self._conv1x1(elu(h), "output_convs/shortcut_layer/conv1x1_b1")
            sc = self._conv1x1(elu(sc), "output_convs/shortcut_layer/conv1x1_b2")
            out = main + sc                                # [b,256,T,1]
            return out.squeeze(-1).permute(0, 2, 1)        # [b,T,256]

        def _conv1x1(self, x, prefix):
            w = self._g(prefix + "/conv/kernel")
            bdat = self._g(prefix + "/conv/bias")
            return F.conv2d(x, w.permute(3, 2, 0, 1).to(x.dtype), bias=bdat.to(x.dtype))

    def rvq_encode(embeddings, quantizer_embedding, num_levels=12):
        """embeddings [b,T,256] -> codes [b,T,num_levels] via residual nearest-neighbor."""
        residual = embeddings
        codes = []
        for i in range(num_levels):
            cb = quantizer_embedding[i]
            d = (residual.pow(2).sum(-1, keepdim=True)
                 - 2 * residual @ cb.t()
                 + cb.pow(2).sum(-1)[None, None, :])
            idx = d.argmin(-1)
            codes.append(idx)
            residual = residual - cb[idx]
        return torch.stack(codes, dim=-1)

    def load_spectrostream_encoder(encoder_path, dtype=torch.float32):
        # Encoder weights ship in the standalone resources/spectrostream/encoder.safetensors
        # under params/encoder/ (NOT in the mrt2_*.safetensors checkpoint).
        w = {}
        with safe_open(str(encoder_path), "numpy") as f:
            for k in f.keys():
                if k.startswith("params/encoder/"):
                    w[k[len("params/encoder/"):]] = torch.from_numpy(np.asarray(f.get_tensor(k))).to(dtype)
        if not w:
            raise ValueError(f"No params/encoder/ weights in {encoder_path}")
        return SpectroStreamEncoder(w)

    return SpectroStreamEncoder, rvq_encode, load_spectrostream_encoder


def _resample_audio_fft(clip: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    """Resample clip [N, C] float32 from orig_sr to target_sr via FFT
    (Fourier-domain zero-padding/truncation — the same technique
    scipy.signal.resample uses), so MRT2-Torch's starting point works with
    any source sample rate without adding a new dependency (no scipy/
    torchaudio/librosa required — everything here is plain numpy, which
    this file already depends on).

    This assumes near-periodicity across the clip, which can ring slightly
    at the very edges of whatever's passed in — encode_start_point_tokens_mrt2torch()
    already resamples a window padded with a margin on each side and trims
    the margin back off afterward, so that ringing lands outside the
    region that's actually used. Good enough for seeding a continuation;
    not a mastering-grade resampler, so pre-resampling externally (e.g.
    `ffmpeg -ar 48000`) is still the better choice for critical work.
    """
    if orig_sr == target_sr:
        return clip
    n_in = clip.shape[0]
    n_out = int(round(n_in * target_sr / orig_sr))
    if n_out <= 0:
        return clip[:0]
    spec = np.fft.rfft(clip, axis=0)          # [n_in//2+1, C]
    n_out_freq = n_out // 2 + 1
    if n_out_freq <= spec.shape[0]:
        spec_new = spec[:n_out_freq]
    else:
        spec_new = np.pad(spec, ((0, n_out_freq - spec.shape[0]), (0, 0)))
    out = np.fft.irfft(spec_new, n=n_out, axis=0) * (n_out / n_in)
    return out.astype(np.float32)


def load_style_audio_slice_mrt2torch(source_path: str, mode: str, custom_time: float,
                                      duration_seconds: float):
    """Load a bounded slice of a source audio file as a (samples,
    sample_rate) tuple at MusicCoCa's own 16kHz, for use as an
    audio-derived style embedding source on MRT2-Torch.
    model.processor.embed() dispatches on input type, and a (samples, sr)
    tuple routes straight to the audio tower (MusicCoCa.embed_audio()) —
    confirmed working via a standalone probe script
    (mrt2_torch_style_audio_probe.py) before being wired in here: the
    resulting embedding both ranks plausible genre-word descriptors
    highest by cosine similarity, and produces continuations audibly
    influenced by the source clip versus a text-styled control. (The
    audio tower's own module docstring claims "not yet ported" — that
    appears to be stale, left over from an earlier stage of the port; see
    MaRTiNE's project notes for the full verification trail.)

    Only a bounded slice is ever loaded/embedded — never the whole file —
    mirroring load_style_audio_slice()'s (MRT1/MRT2-JAX) same reasoning:
    the audio tower processes in fixed-length clips and mean-pools, so
    there's no benefit to (and real memory risk in) handing it more than
    the requested window.

    Source audio at any sample rate is accepted; only the small slice
    actually needed is resampled to 16kHz, via the same dependency-free
    FFT resampler used for the starting-point feature — this avoids
    needing the optional `resampy` package MusicCoCa.embed_audio() would
    otherwise reach for internally.
    """
    import soundfile as sf

    wav, native_sr = sf.read(source_path, always_2d=True, dtype="float32")
    total_seconds = wav.shape[0] / float(native_sr)
    if total_seconds <= 0:
        raise ValueError(f"No audio found in {source_path!r}.")

    window_start_s, window_end_s = compute_time_window(
        mode, custom_time, total_seconds, duration_seconds)
    start_sample = int(round(window_start_s * native_sr))
    end_sample = int(round(window_end_s * native_sr))
    clip = wav[start_sample:end_sample]
    if clip.shape[0] == 0:
        raise ValueError(
            "Computed an empty style-audio window; check the source audio and settings."
        )

    MUSICCOCA_SR = 16000
    if native_sr != MUSICCOCA_SR:
        clip = _resample_audio_fft(clip, native_sr, MUSICCOCA_SR)
    return (clip, MUSICCOCA_SR)


def encode_start_point_tokens_mrt2torch(model, encoder, rvq_encode, source_path: str,
                                         mode: str, custom_time: float,
                                         duration_seconds: float):
    """Encode a window of a source audio file into MRT2-Torch's
    prefill_f() seed_codes format: a [1, N, Q] int64 torch tensor of raw
    SpectroStream RVQ codes (0..codebook_size-1), on the model's device.

      mode='head':   the first duration_seconds of the source.
      mode='tail':   the last duration_seconds of the source.
      mode='attime': the duration_seconds immediately preceding custom_time.

    Unlike MRT1's fixed 10s context_length_frames window, duration_seconds
    here is a genuinely free parameter — MRT2-Torch's prefill has no fixed
    buffer size (it populates a KV cache instead of filling a named
    buffer), though the model's own receptive field is ~19.7s and good
    continuation quality reportedly tolerates seed audio up to ~60s (per
    the official MLX export script's own tuning notes).

    Only a bounded slice around the target window is ever loaded/encoded
    (plus a short margin, clamped to the source's own bounds), regardless
    of how long the source file is — same reasoning as MRT1's
    encode_start_point_tokens(): encoding an entire multi-minute file in
    one forward pass risks exhausting memory.

    Source audio at any sample rate is accepted: the window is computed
    and sliced at the file's native rate (window timing in seconds is
    rate-independent), and only that small slice — not the whole file —
    is resampled to 48kHz (MRT2-Torch's own SR constant) if needed, via
    _resample_audio_fft(). Resampling only the slice keeps this cheap even
    for long source files.
    """
    import torch
    import soundfile as sf

    wav, native_sr = sf.read(source_path, always_2d=True, dtype="float32")
    if wav.shape[1] == 1:
        wav = np.repeat(wav, 2, axis=1)
    elif wav.shape[1] > 2:
        wav = wav[:, :2]

    total_seconds = wav.shape[0] / float(native_sr)
    if total_seconds <= 0:
        raise ValueError(f"No audio found in {source_path!r}.")

    window_start_s, window_end_s = compute_time_window(
        mode, custom_time, total_seconds, duration_seconds)

    margin_seconds = 2.0
    encode_start_s = max(0.0, window_start_s - margin_seconds)
    encode_end_s = min(total_seconds, window_end_s + margin_seconds)
    start_sample = int(round(encode_start_s * native_sr))
    end_sample = int(round(encode_end_s * native_sr))
    clip = wav[start_sample:end_sample]
    if clip.shape[0] == 0:
        raise ValueError(
            "Computed an empty starting-point window; check the source audio and settings."
        )

    if native_sr != 48000:
        clip = _resample_audio_fft(clip, native_sr, 48000)

    device = model._dev
    Q = model.config.num_codebooks
    with torch.no_grad():
        wav_t = torch.from_numpy(clip).unsqueeze(0).to(device).float()  # [1,S,2]
        feats = encoder.forward_features(wav_t)                         # [1,T,256]
        codes = rvq_encode(feats, model.quant.float(), Q)               # [1,T,Q] raw ints @ 25Hz

    frame_rate = 25.0  # SpectroStream token rate (confirmed via magenta_rt/torch/finetune.py)
    lead_in_frames = int(round((window_start_s - encode_start_s) * frame_rate))
    window_frames = int(round((window_end_s - window_start_s) * frame_rate))
    window_frames = max(0, min(window_frames, codes.shape[1] - lead_in_frames))
    seed_codes = codes[:, lead_in_frames:lead_in_frames + window_frames]
    if seed_codes.shape[1] == 0:
        raise ValueError(
            "Computed an empty starting-point token window; check the source audio and settings."
        )
    return seed_codes.long()


class MRT2TorchBackend(Backend):
    """Uses the community PyTorch/transformers port of MRT2
    (magenta-community/magenta-realtime-2[-small]) instead of the original
    JAX implementation. Architecturally a sibling of MRT2Backend — same
    768-dim MusicCoCa embedding space, same per-frame notes/drums encoding
    for MIDI conditioning — so all the skew/scale/interpolation/MIDI helper
    functions above are reused completely unchanged. The differences are
    mechanical: style embeddings must be explicitly tokenized to 12 RVQ
    ints before generate() (rather than passed as raw floats), seeding is
    a plain per-job argument (no JAX-style recompile-on-reseed), and
    generate() returns a raw numpy waveform instead of a Waveform object
    (so audio is concatenated with numpy and written with soundfile).
    """

    name = "MRT2-Torch"
    SIZES = ["mrt2_base", "mrt2_small"]
    DEFAULT_TEMPERATURE = 1.3
    DEFAULT_GUIDANCE = 3.0
    SAMPLE_RATE = 48000
    REPO_IDS = {
        "mrt2_base": "magenta-community/magenta-realtime-2",
        "mrt2_small": "magenta-community/magenta-realtime-2-small",
    }

    def load(self, variant: str, deterministic: bool):
        self.variant = variant
        self.deterministic = deterministic

        if deterministic:
            # Must be set before torch/cuBLAS ever touches the GPU — cuBLAS
            # reads this at handle-creation time (the first CUDA matmul-type
            # op), not when use_deterministic_algorithms() is called. Since
            # this is the only place in the whole tool that imports torch,
            # setting it here, before `import torch`, is as early as it can
            # be within a single run. (It can't retroactively fix things if
            # this backend was already loaded non-deterministically earlier
            # in the same process — that would need a fresh restart.)
            os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

        try:
            import torch
            from transformers import AutoModel
            from huggingface_hub import snapshot_download
            import soundfile as sf
        except ImportError as e:
            raise ImportError(
                "Failed to import MRT2-Torch dependencies (torch / transformers / "
                "huggingface_hub / soundfile). Make sure you're running this in "
                "the MRT2-Torch virtualenv: pip install torch transformers "
                "sentencepiece soundfile huggingface_hub."
            ) from e

        self._torch = torch
        self._sf = sf

        repo_id = self.REPO_IDS.get(variant)
        if repo_id is None:
            raise ValueError(f"Unknown MRT2-Torch variant: {variant!r}")

        device = "cuda" if torch.cuda.is_available() else "cpu"

        dtype = torch.float32
        if device == "cuda":
            try:
                gpu_name = torch.cuda.get_device_name(0)
                cap = torch.cuda.get_device_capability(0)
                self.log(f"[MRT2-Torch] GPU: {gpu_name} (compute capability {cap[0]}.{cap[1]})")
            except Exception:
                pass
            try:
                bf16_ok = torch.cuda.is_bf16_supported()
            except Exception:
                bf16_ok = True  # can't check; don't second-guess a value we can't verify
            if bf16_ok:
                dtype = torch.bfloat16
            else:
                self.log(
                    "[MRT2-Torch] This GPU doesn't support bfloat16 natively — using "
                    "float32 instead. (bfloat16 on unsupported hardware runs emulated "
                    "rather than accelerated, which can be dramatically slower — this "
                    "was ruled out as the cause of any slowness on GPUs that do "
                    "support it natively, e.g. RTX 30xx/40xx, A100/H100.)"
                )

        if device == "cpu":
            self.log(
                "[MRT2-Torch] WARNING: torch.cuda.is_available() is False — "
                "running on CPU, which will be dramatically slower than GPU "
                "(expect minutes per job rather than seconds). If you have an "
                "NVIDIA GPU, this usually means the installed torch wheel is "
                "CPU-only. Check with: python -c \"import torch; "
                "print(torch.cuda.is_available())\" — if that prints False, "
                "reinstall with: pip install torch --index-url "
                "https://download.pytorch.org/whl/cu121 (matching your CUDA "
                "version; check with nvidia-smi)."
            )

        if deterministic:
            try:
                torch.use_deterministic_algorithms(True)
            except Exception:
                pass
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False

        # Explicitly download (and hash-verify) the repo's files before ever
        # touching AutoModel/load_processor. sentencepiece's native Load()
        # has been observed to crash the whole process (a Windows access
        # violation, not a catchable Python exception) when given a
        # truncated/corrupted spm.model, so we'd rather have huggingface_hub
        # catch and re-fetch an incomplete file here — with a normal,
        # catchable exception on failure — than find out inside sentepiece.
        self.log(f"[MRT2-Torch] Verifying/downloading {repo_id} files...")
        try:
            snapshot_download(repo_id=repo_id)
        except Exception as e:
            raise RuntimeError(
                f"Failed to download/verify {repo_id} from Hugging Face: {e}. "
                "If this keeps happening even right after a fresh download, "
                "it's more likely a local sentencepiece/protobuf install "
                "conflict than a bad download — see the module docstring "
                "for troubleshooting steps."
            ) from e
        self.log("[MRT2-Torch] Files verified.")

        self.log(f"[MRT2-Torch] Loading {repo_id} (device={device}, dtype={dtype})...")
        # Deliberately NOT passing dtype/torch_dtype into from_pretrained: on
        # some transformers versions that kwarg isn't consumed by
        # AutoModel/AutoConfig and instead gets stored as a raw attribute on
        # the config object, which then fails to JSON-serialize (a torch
        # dtype isn't JSON-serializable) as soon as transformers tries to
        # log the config's repr. Loading without it and casting afterward
        # via .to() sidesteps that version-dependent kwarg-name issue
        # entirely (the checkpoint's saved dtype gets converted regardless).
        model = AutoModel.from_pretrained(repo_id, trust_remote_code=True)
        model = model.to(device=device, dtype=dtype).eval()
        model.load_processor()
        t_compile = time.time()
        try:
            model.compile_steps()
            self.log(f"[MRT2-Torch] compile_steps() completed in {time.time() - t_compile:.1f}s.")
        except Exception as e:
            self.log(f"[MRT2-Torch] compile_steps() skipped ({e}).")

        self.model = model
        self.style_adapter = _ProcessorStyleAdapter(model.processor)
        self._start_point_encoder = None
        self._start_point_rvq_encode = None
        self.log("[MRT2-Torch] Model ready.")

    def _ensure_start_point_encoder(self):
        """Lazily load+cache the SpectroStream encoder used to turn a
        starting-point audio file into prefill_f() seed tokens — fetched
        once per backend instance (not once per job), the same
        huggingface_hub mechanism as the main checkpoint. See
        encode_start_point_tokens_mrt2torch() / _build_spectrostream_encoder_tools()
        docstrings for what's being loaded and why, and MaRTiNE's project
        notes on the standalone mrt2_torch_prefill_probe.py research script
        that first confirmed this mechanism actually works."""
        if self._start_point_encoder is not None:
            return
        torch = self._torch
        model = self.model
        self.log("[MRT2-Torch] Loading SpectroStream encoder for starting point "
                  "(one-time; cached for the rest of this run)...")
        from huggingface_hub import hf_hub_download
        encoder_weights_path = hf_hub_download(
            repo_id="google/magenta-realtime-2",
            filename="resources/spectrostream/encoder.safetensors",
        )
        ss_module = _resolve_cached_spectrostream_module(model)
        _, rvq_encode, load_spectrostream_encoder = _build_spectrostream_encoder_tools(ss_module)
        encoder = load_spectrostream_encoder(encoder_weights_path, dtype=torch.float32)
        self._start_point_encoder = encoder.to(model._dev).eval()
        self._start_point_rvq_encode = rvq_encode
        self.log("[MRT2-Torch] SpectroStream encoder ready.")

    def _build_start_point_state(self, style_tokens, start_point_path, start_point_mode,
                                  start_point_time, start_point_duration,
                                  guidance, cfg_notes, cfg_drums, seed):
        """Build a generate()-ready state dict prefilled from a starting-
        point audio file, via prefill_f() — see encode_start_point_tokens_mrt2torch()
        for how the seed tokens are produced. The prefill step's own
        conditioning always uses notes=None/drums=None: it represents the
        seed audio, which predates anything a MIDI file might drive
        afterward, so it has no notes/drums of its own to encode."""
        model = self.model
        torch = self._torch
        self._ensure_start_point_encoder()
        duration = float(start_point_duration) if start_point_duration else 8.0
        seed_codes = encode_start_point_tokens_mrt2torch(
            model, self._start_point_encoder, self._start_point_rvq_encode,
            start_point_path, start_point_mode, start_point_time, duration,
        )
        cond = model._resolve_conditioning(
            style_tokens, None, None, float(guidance), float(cfg_notes), float(cfg_drums))
        source_frame = model.depthformer.encode(cond).to(model._dt)
        dstate = model.depthformer.decoder.init_streaming_f(1, model._dev, model._dt)
        model.prefill_f(dstate, source_frame, seed_codes.to(model._dev))
        gen = torch.Generator(device=model._dev).manual_seed(seed)
        return {"dstate": dstate, "gen": gen, "decode_state": model.init_decode_state()}

    def run_job(self, skews, text_prompt, temperature, topk, guidance, seed,
                num_chunks, crossfade, zero_out, cfg_notes, cfg_drums,
                global_scale, prompt_b, alpha, interpolate,
                midi_path, midi_duration, midi_start_time, midi_onset_window,
                midi_use_free_token, start_point_path, start_point_mode,
                start_point_time, start_point_duration, style_audio_path, style_audio_mode,
                style_audio_time, style_audio_duration, style_audio_source_type,
                extra):
        # crossfade is MRT1-only; retained in the job spec for filename parity.
        # Style-from-audio now works on this backend too — see
        # load_style_audio_slice_mrt2torch() for the mechanism and
        # MaRTiNE's project notes for how it was verified (a standalone
        # probe script, mrt2_torch_style_audio_probe.py, before being wired
        # in here). Starting point is likewise confirmed-working (via
        # prefill_f()); see encode_start_point_tokens_mrt2torch().
        # inference_mode() disables autograd graph-building for everything
        # in this block (embedding, tokenizing, and every generate() call).
        # Without it, PyTorch tracks gradients for a backward pass that
        # will never happen — extra memory and compute overhead on every
        # single call, and a common cause of PyTorch inference being
        # unexpectedly slow. Harmless to nest even if generate() already
        # does this internally.
        with self._torch.inference_mode():
            model = self.model
            frames_per_chunk = int(extra.get("frames_per_chunk", MRT2Backend.FRAMES_PER_CHUNK_DEFAULT))

            # style_audio_path may be a CSV embedding (raw array, bypassing
            # self.style_adapter entirely) or a real audio-file source,
            # embedded via self.style_adapter -> model.processor.embed()
            # (which dispatches to the audio tower for a (samples, sr)
            # tuple) the same way text is.
            prompt_a_source = text_prompt
            if style_audio_path:
                if style_audio_source_type == "csv":
                    prompt_a_source = load_style_csv_embedding(style_audio_path)
                else:
                    prompt_a_source = load_style_audio_slice_mrt2torch(
                        style_audio_path, style_audio_mode, style_audio_time,
                        style_audio_duration,
                    )
            style_emb = compute_style_embedding(self.style_adapter, prompt_a_source, prompt_b, alpha, interpolate)
            modified_emb = intervene(style_emb, skews, zero_out, 0, global_scale=global_scale)
            # generate() only accepts a text string or pre-tokenized 12 RVQ ints
            # for style — not a raw embedding — so tokenize explicitly here.
            style_tokens = _to_int_tokens(model.processor.tokenize(modified_emb))

            if midi_path:
                # Same frame-by-frame requirement as MRT2Backend: one frame of
                # notes/drums conditioning per generate() call, state threaded
                # through. Unlike the JAX backend, seed doesn't require a
                # recompile — it's just consumed once, on the first (state=None)
                # call, and carried forward inside state afterward.
                frames_notes, frames_drums = midi_to_frames(
                    midi_path, duration=midi_duration, start_time=midi_start_time,
                    onset_window_frames=midi_onset_window, use_free_token=midi_use_free_token,
                )
                num_frames = len(frames_notes)
                self.log(f"[MRT2-Torch] MIDI: {os.path.basename(midi_path)} -> "
                         f"{num_frames} frames ({num_frames / MIDI_FRAME_RATE:.2f}s)")

                state = None
                if start_point_path:
                    state = self._build_start_point_state(
                        style_tokens, start_point_path, start_point_mode,
                        start_point_time, start_point_duration,
                        guidance, cfg_notes, cfg_drums, seed,
                    )
                chunks = []
                checkpoint_every = max(1, num_frames // 10)
                for i, (notes, drums) in enumerate(zip(frames_notes, frames_drums)):
                    wav, state = model.generate(
                        style=style_tokens,
                        notes=notes,
                        drums=drums,
                        state=state,
                        temperature=float(temperature),
                        top_k=topk,
                        cfg_musiccoca=float(guidance),
                        cfg_notes=float(cfg_notes),
                        cfg_drums=float(cfg_drums),
                        frames=1,
                        seed=seed,
                    )
                    chunks.append(_to_numpy_wav(wav))
                    if (i + 1) % checkpoint_every == 0 or (i + 1) == num_frames:
                        self.log(f"[MRT2-Torch]   ...{i + 1}/{num_frames} frames generated")

                full_wav = np.concatenate(chunks, axis=0)
                seconds = full_wav.shape[0] / self.SAMPLE_RATE
                return full_wav, seconds, self.SAMPLE_RATE

            # Non-MIDI path: batches of frames_per_chunk frames per call, as with MRT2Backend.
            state = None
            if start_point_path:
                state = self._build_start_point_state(
                    style_tokens, start_point_path, start_point_mode,
                    start_point_time, start_point_duration,
                    guidance, cfg_notes, cfg_drums, seed,
                )
            chunks = []
            for i in range(num_chunks):
                wav, state = model.generate(
                    style=style_tokens,
                    state=state,
                    temperature=float(temperature),
                    top_k=topk,
                    cfg_musiccoca=float(guidance),
                    cfg_notes=float(cfg_notes),
                    cfg_drums=float(cfg_drums),
                    frames=frames_per_chunk,
                    seed=seed,
                )
                chunks.append(_to_numpy_wav(wav))

            full_wav = np.concatenate(chunks, axis=0)
            seconds = full_wav.shape[0] / self.SAMPLE_RATE
            return full_wav, seconds, self.SAMPLE_RATE

    def write(self, audio_obj, path: str):
        self._sf.write(path, audio_obj, self.SAMPLE_RATE)


BACKENDS = {"MRT1": MRT1Backend, "MRT2": MRT2Backend, "MRT2-Torch": MRT2TorchBackend}


# =====================================================================
# Survey / job-list construction
# =====================================================================

@dataclass
class SurveyConfig:
    version: str                      # 'MRT1' or 'MRT2'
    variant: str                      # size/tag
    deterministic: bool
    output_dir: str
    include_skew: bool
    dimension_spec: dict
    magnitude_spec: dict
    prompt_spec: dict
    temperature_spec: dict
    topk_spec: dict
    guidance_spec: dict
    seed_spec: dict
    num_chunks_spec: dict
    crossfade_spec: dict               # MRT1 only, ignored for MRT2
    cfg_notes_spec: dict                # MRT2 only, ignored for MRT1
    cfg_drums_spec: dict                # MRT2 only, ignored for MRT1
    global_scale_spec: dict
    zero_out_values: list              # [0], [1], or [0, 1]
    include_multi_skew: bool = False
    multi_skew_list_str: str = ""
    multi_skew_mode: str = "concurrent"  # 'concurrent' or 'groups'
    multi_skew_n: Optional[int] = None
    include_interp: bool = False
    prompt_b_spec: dict = field(default_factory=dict)
    alpha_spec: dict = field(default_factory=dict)
    skip_existing: bool = True
    include_midi: bool = False
    midi_source_mode: str = "single"    # 'single' or 'folder'
    midi_path: str = ""
    midi_duration: str = "full"          # '' or 'full' -> whole file; else seconds
    midi_start_time: str = "0.0"
    midi_onset_window: str = "1"
    midi_use_free_token: bool = False
    include_start_point: bool = False
    start_point_source_mode: str = "single"  # 'single' or 'folder'
    start_point_path: str = ""
    start_point_mode: str = "head"           # 'head', 'tail', or 'attime'
    start_point_time: str = "0.0"            # only used when mode == 'attime'
    start_point_duration: str = "8.0"        # MRT2-Torch only; MRT1's window is fixed-length
    include_style_audio: bool = False
    style_audio_tether: bool = False         # use the starting-point's own file/window instead
    style_audio_source_type: str = "audio"   # 'audio' or 'csv'
    style_audio_source_mode: str = "single"  # 'single' or 'folder'
    style_audio_path: str = ""
    style_audio_mode: str = "head"           # 'head', 'tail', or 'attime'
    style_audio_time: str = "0.0"            # only used when mode == 'attime'
    style_audio_duration: str = "10.0"       # seconds of audio to pool over
    extra: dict = field(default_factory=dict)  # e.g. frames_per_chunk


def build_job_list(cfg: SurveyConfig) -> List[dict]:
    """Cartesian product across every swept axis, mirroring the nested
    hard-coded loops from the original scripts but generalized to any
    combination of Fixed/List/Range choices.
    """
    dims = generate_values(**cfg.dimension_spec, val_type=int) if cfg.include_skew else [None]
    mags = generate_values(**cfg.magnitude_spec, val_type=float) if cfg.include_skew else [None]
    prompts = generate_values(**cfg.prompt_spec, val_type=str, allow_empty_fixed=True)
    temps = generate_values(**cfg.temperature_spec, val_type=float)
    topks = generate_values(**cfg.topk_spec, val_type=int)
    guides = generate_values(**cfg.guidance_spec, val_type=float)
    seeds = generate_values(**cfg.seed_spec, val_type=int)
    chunks_ = generate_values(**cfg.num_chunks_spec, val_type=int)
    crossfades = generate_values(**cfg.crossfade_spec, val_type=int) if cfg.version == "MRT1" else [4]
    global_scales = generate_values(**cfg.global_scale_spec, val_type=float)
    if cfg.version in MRT2_LIKE_VERSIONS:
        cfg_notes_list = generate_values(**cfg.cfg_notes_spec, val_type=float)
        cfg_drums_list = generate_values(**cfg.cfg_drums_spec, val_type=float)
    else:
        cfg_notes_list = [1.0]
        cfg_drums_list = [1.0]
    zero_outs = cfg.zero_out_values

    # Multi-skew: independent of the single Dimension/Magnitude sweep above.
    # Each "group" is a list of [dimension, magnitude] pairs applied together
    # in one job; when both this and the single skew are enabled, the two
    # are concatenated per job (both axes are still swept independently).
    if cfg.include_multi_skew:
        multi_pairs = parse_skew_list(cfg.multi_skew_list_str)
        multi_groups = build_multi_skew_groups(multi_pairs, cfg.multi_skew_mode, cfg.multi_skew_n)
    else:
        multi_groups = [[]]

    # Prompt interpolation/extrapolation: only sweep prompt_b/alpha when
    # enabled, so the default behavior (single prompt, no blend) is
    # completely unaffected.
    if cfg.include_interp:
        prompt_b_list = generate_values(**cfg.prompt_b_spec, val_type=str, allow_empty_fixed=True)
        alpha_list = generate_values(**cfg.alpha_spec, val_type=float)
    else:
        prompt_b_list = [None]
        alpha_list = [0.0]

    # MIDI conditioning: MRT2 / MRT2-Torch only. A single file contributes
    # one value; a folder contributes one value per .mid/.midi file found,
    # so the whole folder is naturally surveyed as its own sweep axis
    # alongside everything else. Duration/start-time/onset-window/free-token
    # are fixed per-run settings rather than swept, to keep this contained.
    if cfg.include_midi:
        if cfg.version not in MRT2_LIKE_VERSIONS:
            raise ValueError(
                "MIDI conditioning is only supported for MRT2 and MRT2-Torch — "
                "switch version or disable MIDI conditioning."
            )
        midi_files = list_midi_files(cfg.midi_path, cfg.midi_source_mode)
        midi_duration_val = parse_duration_string(cfg.midi_duration)
        start_str = (cfg.midi_start_time or "").strip()
        try:
            midi_start_time_val = float(start_str) if start_str else 0.0
        except ValueError:
            raise ValueError(f"MIDI start time must be a number, got {cfg.midi_start_time!r}.")
        window_str = (cfg.midi_onset_window or "").strip()
        try:
            midi_onset_window_val = int(window_str) if window_str else 1
        except ValueError:
            raise ValueError(
                f"MIDI onset window (frames) must be an integer, got {cfg.midi_onset_window!r}."
            )
    else:
        midi_files = [None]
        midi_duration_val = None
        midi_start_time_val = 0.0
        midi_onset_window_val = 1

    # Starting point: MRT1 (via context_tokens) and MRT2-Torch (via
    # prefill_f() — confirmed working; see encode_start_point_tokens_mrt2torch()
    # and MaRTiNE's project notes) — not the JAX MRT2 backend, which has no
    # known equivalent. A single file contributes one value; a folder
    # contributes one value per recognized audio file found, surveyed as
    # its own axis alongside everything else. Mode/custom-time are fixed
    # per-run settings rather than swept, same treatment as MIDI's
    # duration/start-time/onset-window.
    if cfg.include_start_point:
        if cfg.version not in ("MRT1", "MRT2-Torch"):
            raise ValueError(
                "Starting point is only supported for MRT1 and MRT2-Torch — "
                "switch version or disable the starting point."
            )
        start_point_files = list_audio_files(cfg.start_point_path, cfg.start_point_source_mode)
        if cfg.start_point_mode == "attime":
            time_str = (cfg.start_point_time or "").strip()
            if not time_str:
                raise ValueError("Custom time is required when using 'At custom time' mode.")
            try:
                start_point_time_val = float(time_str)
            except ValueError:
                raise ValueError(
                    f"Custom time must be a number of seconds, got {cfg.start_point_time!r}."
                )
            if start_point_time_val <= 0:
                raise ValueError("Custom time must be greater than 0.")
        else:
            start_point_time_val = 0.0
        # Duration is a genuinely free parameter only for MRT2-Torch's
        # prefill (no fixed buffer size, unlike MRT1's context_length_frames
        # window, which this has no effect on).
        if cfg.version == "MRT2-Torch":
            duration_str = (cfg.start_point_duration or "").strip()
            try:
                start_point_duration_val = float(duration_str) if duration_str else 8.0
            except ValueError:
                raise ValueError(
                    f"Starting-point duration must be a number of seconds, "
                    f"got {cfg.start_point_duration!r}."
                )
            if start_point_duration_val <= 0:
                raise ValueError("Starting-point duration must be greater than 0.")
        else:
            start_point_duration_val = None
    else:
        start_point_files = [None]
        start_point_time_val = 0.0
        start_point_duration_val = None

    # Style from audio or CSV — works on any version now (confirmed via
    # standalone probes for MRT2's JAX embed_style() and MRT2-Torch's audio
    # tower before being wired in here; see project notes). Either an
    # independently swept source (single file or folder, like Starting
    # Point) — an audio file (sliced and embedded) or a CSV file (a raw
    # 768-value embedding, used directly) — or, for the audio case only,
    # tethered to the starting point's own file + window, so the exact
    # same slice of audio informs both what the model continues from and
    # what style it aims for (tethering therefore needs a version that
    # supports a starting point too: MRT1 or MRT2-Torch, not JAX MRT2).
    # When not tethered, mode/custom-time/duration are fixed per-run
    # settings rather than swept, mirroring MIDI's treatment; none of
    # those apply to a CSV embedding, which has no time-window concept.
    if cfg.include_style_audio:
        if cfg.style_audio_tether and cfg.style_audio_source_type == "csv":
            raise ValueError(
                "Tethering only applies to an audio source (it reuses the "
                "starting point's time window) — a CSV embedding has no such "
                "window to share."
            )
        if cfg.style_audio_tether and cfg.version not in ("MRT1", "MRT2-Torch"):
            raise ValueError(
                "Tethering reuses the starting point's own window, so it "
                "needs a version with starting-point support (MRT1 or "
                "MRT2-Torch) — switch version, or use independent "
                "style-audio settings instead."
            )
        if cfg.style_audio_tether:
            if not cfg.include_start_point:
                raise ValueError(
                    "Tethering style-from-audio to the starting point requires "
                    "'Use starting point' to be enabled too."
                )
            style_audio_files = [None]  # resolved per-job below, mirroring start_point
            style_audio_time_val = 0.0
            style_audio_duration_val = None
        elif cfg.style_audio_source_type == "csv":
            style_audio_files = list_csv_files(cfg.style_audio_path, cfg.style_audio_source_mode)
            style_audio_time_val = 0.0
            style_audio_duration_val = None
        else:
            style_audio_files = list_audio_files(cfg.style_audio_path, cfg.style_audio_source_mode)
            if cfg.style_audio_mode == "attime":
                time_str = (cfg.style_audio_time or "").strip()
                if not time_str:
                    raise ValueError(
                        "Custom time is required when using 'At custom time' mode "
                        "for style-from-audio."
                    )
                try:
                    style_audio_time_val = float(time_str)
                except ValueError:
                    raise ValueError(
                        f"Style-from-audio custom time must be a number of seconds, "
                        f"got {cfg.style_audio_time!r}."
                    )
                if style_audio_time_val <= 0:
                    raise ValueError("Style-from-audio custom time must be greater than 0.")
            else:
                style_audio_time_val = 0.0
            duration_str = (cfg.style_audio_duration or "").strip()
            try:
                style_audio_duration_val = float(duration_str) if duration_str else 10.0
            except ValueError:
                raise ValueError(
                    f"Style-from-audio duration must be a number of seconds, "
                    f"got {cfg.style_audio_duration!r}."
                )
            if style_audio_duration_val <= 0:
                raise ValueError("Style-from-audio duration must be greater than 0.")
    else:
        style_audio_files = [None]
        style_audio_time_val = 0.0
        style_audio_duration_val = None

    jobs = []
    for (dim, mag, prompt, temp, topk, guidance, seed, nchunks, crossfade,
         cfg_notes, cfg_drums, global_scale, multi_group, prompt_b, alpha,
         midi_file, start_point_file, style_audio_file, zo) in itertools.product(
        dims, mags, prompts, temps, topks, guides, seeds, chunks_, crossfades,
        cfg_notes_list, cfg_drums_list, global_scales, multi_groups,
        prompt_b_list, alpha_list, midi_files, start_point_files,
        style_audio_files, zero_outs
    ):
        single_skew = [[dim, mag]] if (cfg.include_skew and dim is not None) else []
        skews = single_skew + [list(p) for p in multi_group]

        if cfg.include_style_audio and cfg.style_audio_tether:
            # Mirror whatever this job's starting point resolved to, so the
            # style read and the continuation come from the same slice.
            # Tethering only ever applies to an audio source (validated
            # above), never CSV. MRT1's window length is a fixed 10s
            # (context_length_frames) regardless of setting, hence None
            # here for MRT1 (load_style_audio_slice() resolves that same
            # default); MRT2-Torch has no such fixed length, so its own
            # start_point_duration_val (whatever the job's actual prefill
            # window used) is passed through directly instead.
            job_style_audio_path = start_point_file
            job_style_audio_mode = cfg.start_point_mode
            job_style_audio_time = start_point_time_val
            job_style_audio_duration = (
                start_point_duration_val if cfg.version == "MRT2-Torch" else None
            )
            job_style_audio_source_type = "audio"
        elif cfg.include_style_audio:
            job_style_audio_path = style_audio_file
            job_style_audio_mode = cfg.style_audio_mode if cfg.style_audio_source_type == "audio" else None
            job_style_audio_time = style_audio_time_val
            job_style_audio_duration = style_audio_duration_val
            job_style_audio_source_type = cfg.style_audio_source_type
        else:
            job_style_audio_path = None
            job_style_audio_mode = None
            job_style_audio_time = 0.0
            job_style_audio_duration = None
            job_style_audio_source_type = "audio"

        jobs.append(dict(
            skews=skews, text_prompt=prompt, temperature=temp, topk=topk,
            guidance=guidance, seed=seed, num_chunks=nchunks, crossfade=crossfade,
            cfg_notes=cfg_notes, cfg_drums=cfg_drums, global_scale=global_scale,
            prompt_b=prompt_b, alpha=alpha, interpolate=cfg.include_interp,
            midi_path=midi_file, midi_duration=midi_duration_val,
            midi_start_time=midi_start_time_val, midi_onset_window=midi_onset_window_val,
            midi_use_free_token=cfg.midi_use_free_token,
            start_point_path=start_point_file, start_point_mode=cfg.start_point_mode,
            start_point_time=start_point_time_val, start_point_duration=start_point_duration_val,
            style_audio_path=job_style_audio_path, style_audio_mode=job_style_audio_mode,
            style_audio_time=job_style_audio_time, style_audio_duration=job_style_audio_duration,
            style_audio_source_type=job_style_audio_source_type,
            zero_out=zo,
            status="pending", output_path=None,
        ))
    return jobs


# =====================================================================
# Persistence (resume after a crash) and CSV export
# =====================================================================

def config_fingerprint(cfg: SurveyConfig) -> str:
    payload = json.dumps(dataclasses.asdict(cfg), sort_keys=True, default=str)
    return hashlib.md5(payload.encode("utf-8")).hexdigest()


def state_file_path(output_dir: str) -> str:
    return os.path.join(output_dir, ".survey_progress.json")


def load_state(output_dir: str) -> Optional[dict]:
    path = state_file_path(output_dir)
    if not os.path.exists(path):
        return None
    try:
        with open(path, "r") as f:
            return json.load(f)
    except Exception:
        return None


def save_state(output_dir: str, fingerprint: str, jobs: List[dict]):
    path = state_file_path(output_dir)
    tmp_path = path + ".tmp"
    with open(tmp_path, "w") as f:
        json.dump({"fingerprint": fingerprint, "jobs": jobs}, f)
    os.replace(tmp_path, path)


MANIFEST_FIELDS = [
    "index", "status", "skews", "text_prompt", "interpolate", "prompt_b",
    "alpha", "temperature", "topk", "guidance", "seed", "num_chunks",
    "crossfade", "cfg_notes", "cfg_drums", "global_scale", "midi_path",
    "midi_duration", "midi_start_time", "midi_onset_window",
    "midi_use_free_token", "start_point_path", "start_point_mode",
    "start_point_time", "start_point_duration", "style_audio_path", "style_audio_source_type",
    "style_audio_mode", "style_audio_time", "style_audio_duration",
    "zero_out", "output_path",
]


def export_manifest_csv(output_dir: str, jobs: List[dict]) -> str:
    """Flatten the job list (with per-job status/output_path) into a
    timestamped CSV next to the audio files, so results can be
    sorted/filtered outside this tool, and so successive exports (e.g.
    after resuming a survey) don't overwrite earlier manifests. Returns
    the path written.
    """
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = os.path.join(output_dir, f"survey_manifest_{timestamp}.csv")
    os.makedirs(output_dir, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        for i, job in enumerate(jobs, start=1):
            row = {
                "index": i,
                "status": job.get("status", ""),
                "skews": json.dumps(job.get("skews", [])),
                "text_prompt": job.get("text_prompt", ""),
                "interpolate": job.get("interpolate", False),
                "prompt_b": job.get("prompt_b") or "",
                "alpha": job.get("alpha", 0.0),
                "temperature": job.get("temperature", ""),
                "topk": job.get("topk", ""),
                "guidance": job.get("guidance", ""),
                "seed": job.get("seed", ""),
                "num_chunks": job.get("num_chunks", ""),
                "crossfade": job.get("crossfade", ""),
                "cfg_notes": job.get("cfg_notes", 1.0),
                "cfg_drums": job.get("cfg_drums", 1.0),
                "global_scale": job.get("global_scale", 1.0),
                "midi_path": job.get("midi_path") or "",
                "midi_duration": job.get("midi_duration"),
                "midi_start_time": job.get("midi_start_time", 0.0),
                "midi_onset_window": job.get("midi_onset_window", 1),
                "midi_use_free_token": job.get("midi_use_free_token", False),
                "start_point_path": job.get("start_point_path") or "",
                "start_point_mode": job.get("start_point_mode") or "",
                "start_point_time": job.get("start_point_time", 0.0),
                "start_point_duration": job.get("start_point_duration"),
                "style_audio_path": job.get("style_audio_path") or "",
                "style_audio_source_type": job.get("style_audio_source_type") or "",
                "style_audio_mode": job.get("style_audio_mode") or "",
                "style_audio_time": job.get("style_audio_time", 0.0),
                "style_audio_duration": job.get("style_audio_duration"),
                "zero_out": job.get("zero_out", 0),
                "output_path": job.get("output_path") or "",
            }
            writer.writerow(row)
    return path


class SurveyRunner:
    def __init__(self, backend: Backend, cfg: SurveyConfig, log: Callable[[str], None]):
        self.backend = backend
        self.cfg = cfg
        self.log = log
        self.stop_flag = threading.Event()

    def run(self, jobs: List[dict], resume: bool = False,
            on_progress: Callable[[int, int], None] = None):
        os.makedirs(self.cfg.output_dir, exist_ok=True)
        fingerprint = config_fingerprint(self.cfg)

        if resume:
            state = load_state(self.cfg.output_dir)
            if state is not None and state.get("fingerprint") == fingerprint:
                jobs = state["jobs"]
                done_count = sum(1 for j in jobs if j.get("status") == "done")
                self.log(f"Resuming survey: {done_count}/{len(jobs)} jobs already done.")
            else:
                self.log("No matching saved progress found — starting fresh.")
                resume = False

        if not resume:
            save_state(self.cfg.output_dir, fingerprint, jobs)

        total = len(jobs)
        for i, job in enumerate(jobs, start=1):
            if job.get("status") == "done":
                continue
            if self.stop_flag.is_set():
                self.log(f"Stopped after {i - 1}/{total} jobs.")
                save_state(self.cfg.output_dir, fingerprint, jobs)
                manifest_path = export_manifest_csv(self.cfg.output_dir, jobs)
                self.log(f"Manifest written to {manifest_path}")
                return

            midi_name = None
            if job.get("midi_path"):
                midi_name = os.path.splitext(os.path.basename(job["midi_path"]))[0]

            start_name = None
            if job.get("start_point_path"):
                start_name = os.path.splitext(os.path.basename(job["start_point_path"]))[0]

            style_audio_name = None
            if job.get("style_audio_path"):
                style_audio_name = os.path.splitext(os.path.basename(job["style_audio_path"]))[0]

            fname = build_output_path(
                job["skews"], job["text_prompt"], job["temperature"], job["topk"],
                job["guidance"], job["seed"], job["num_chunks"], job["crossfade"],
                job["zero_out"], self.cfg.variant, self.cfg.deterministic,
                self.cfg.version, cfg_notes=job.get("cfg_notes", 1.0),
                cfg_drums=job.get("cfg_drums", 1.0),
                global_scale=job.get("global_scale", 1.0),
                interpolate=job.get("interpolate", False),
                prompt_b=job.get("prompt_b"), alpha=job.get("alpha", 0.0),
                midi_name=midi_name,
                midi_use_free_token=job.get("midi_use_free_token", False),
                start_name=start_name, start_mode=job.get("start_point_mode"),
                start_time=job.get("start_point_time", 0.0),
                start_duration=job.get("start_point_duration"),
                style_audio_name=style_audio_name, style_audio_mode=job.get("style_audio_mode"),
                style_audio_time=job.get("style_audio_time", 0.0),
                style_audio_duration=job.get("style_audio_duration"),
                style_audio_source_type=job.get("style_audio_source_type", "audio"),
            )
            path = os.path.join(self.cfg.output_dir, fname)

            if self.cfg.skip_existing and os.path.exists(path):
                job["status"] = "done"
                job["output_path"] = path
                self.log(f"[{i}/{total}] SKIPPED (already exists): {path}")
                save_state(self.cfg.output_dir, fingerprint, jobs)
                if on_progress:
                    on_progress(i, total)
                continue

            self.log(f"[{i}/{total}] STARTED: {job}")
            job["status"] = "running"
            save_state(self.cfg.output_dir, fingerprint, jobs)
            try:
                audio_obj, seconds, sr = self.backend.run_job(
                    skews=job["skews"], text_prompt=job["text_prompt"],
                    temperature=job["temperature"], topk=job["topk"],
                    guidance=job["guidance"], seed=job["seed"],
                    num_chunks=job["num_chunks"], crossfade=job["crossfade"],
                    zero_out=job["zero_out"], cfg_notes=job.get("cfg_notes", 1.0),
                    cfg_drums=job.get("cfg_drums", 1.0),
                    global_scale=job.get("global_scale", 1.0),
                    prompt_b=job.get("prompt_b"), alpha=job.get("alpha", 0.0),
                    interpolate=job.get("interpolate", False),
                    midi_path=job.get("midi_path"), midi_duration=job.get("midi_duration"),
                    midi_start_time=job.get("midi_start_time", 0.0),
                    midi_onset_window=job.get("midi_onset_window", 1),
                    midi_use_free_token=job.get("midi_use_free_token", False),
                    start_point_path=job.get("start_point_path"),
                    start_point_mode=job.get("start_point_mode"),
                    start_point_time=job.get("start_point_time", 0.0),
                    start_point_duration=job.get("start_point_duration"),
                    style_audio_path=job.get("style_audio_path"),
                    style_audio_mode=job.get("style_audio_mode"),
                    style_audio_time=job.get("style_audio_time", 0.0),
                    style_audio_duration=job.get("style_audio_duration"),
                    style_audio_source_type=job.get("style_audio_source_type", "audio"),
                    extra=self.cfg.extra,
                )
                self.backend.write(audio_obj, path)
                job["status"] = "done"
                job["output_path"] = path
                self.log(f"[{i}/{total}] FINISHED: {seconds:.2f}s @ {sr}Hz -> {path}")
            except Exception:
                job["status"] = "error"
                self.log(f"[{i}/{total}] ERROR:\n{traceback.format_exc()}")
            save_state(self.cfg.output_dir, fingerprint, jobs)
            if on_progress:
                on_progress(i, total)

        manifest_path = export_manifest_csv(self.cfg.output_dir, jobs)
        self.log(f"Survey complete: {total} jobs. Manifest written to {manifest_path}")


# =====================================================================
# Tkinter GUI
# =====================================================================

class SweepRow(ttk.Frame):
    """A single sweep-parameter row: label + mode selector + inputs that
    swap depending on the chosen mode (Fixed / List / Range)."""

    def __init__(self, parent, label: str, val_type: type = float,
                 default_fixed: str = "0", default_mode: str = "fixed",
                 modes: tuple = ("fixed", "list", "range")):
        super().__init__(parent)
        self.val_type = val_type
        self.modes = modes

        ttk.Label(self, text=label, width=14, anchor="w").grid(row=0, column=0, sticky="w")

        self.mode_var = tk.StringVar(value=default_mode)
        self.mode_box = ttk.Combobox(self, textvariable=self.mode_var, state="readonly",
                                      width=8, values=list(modes))
        self.mode_box.grid(row=0, column=1, padx=4)
        self.mode_box.bind("<<ComboboxSelected>>", lambda e: self._refresh())

        self.fixed_var = tk.StringVar(value=default_fixed)
        self.list_var = tk.StringVar(value="")
        self.start_var = tk.StringVar(value="")
        self.end_var = tk.StringVar(value="")
        self.step_var = tk.StringVar(value="")

        self.fixed_entry = ttk.Entry(self, textvariable=self.fixed_var, width=14)

        self.list_entry = ttk.Entry(self, textvariable=self.list_var, width=34)

        self.range_frame = ttk.Frame(self)
        ttk.Label(self.range_frame, text="start").grid(row=0, column=0)
        ttk.Entry(self.range_frame, textvariable=self.start_var, width=8).grid(row=0, column=1, padx=2)
        ttk.Label(self.range_frame, text="end").grid(row=0, column=2)
        ttk.Entry(self.range_frame, textvariable=self.end_var, width=8).grid(row=0, column=3, padx=2)
        ttk.Label(self.range_frame, text="step").grid(row=0, column=4)
        ttk.Entry(self.range_frame, textvariable=self.step_var, width=8).grid(row=0, column=5, padx=2)

        self._refresh()

    def _refresh(self):
        for w in (self.fixed_entry, self.list_entry, self.range_frame):
            w.grid_forget()
        mode = self.mode_var.get()
        if mode == "fixed":
            self.fixed_entry.grid(row=0, column=2, sticky="w")
        elif mode == "list":
            self.list_entry.grid(row=0, column=2, sticky="w")
        elif mode == "range":
            self.range_frame.grid(row=0, column=2, sticky="w")

    def spec(self) -> dict:
        mode = self.mode_var.get()
        return dict(
            mode=mode,
            fixed=self.fixed_var.get(),
            list_str=self.list_var.get(),
            range_start=self.start_var.get() or None,
            range_end=self.end_var.get() or None,
            range_step=self.step_var.get() or None,
        )

    def set_enabled(self, enabled: bool):
        """Grey the whole row out (used when a parameter doesn't apply
        to the currently selected version, or is moot for the current
        job configuration)."""
        self.mode_box.configure(state=("readonly" if enabled else "disabled"))
        entry_state = "normal" if enabled else "disabled"
        for w in (self.fixed_entry, self.list_entry):
            w.configure(state=entry_state)
        for child in self.range_frame.winfo_children():
            try:
                child.configure(state=entry_state)
            except tk.TclError:
                pass


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Magenta RT Numerical-Prompting Survey Tool")
        self.geometry("920x700")

        self.backend: Optional[Backend] = None
        self.log_queue: "queue.Queue[str]" = queue.Queue()
        self.runner: Optional[SurveyRunner] = None
        self.run_thread: Optional[threading.Thread] = None

        self._build_ui()
        self.after(150, self._drain_log_queue)

    # ---------------- UI construction ----------------

    def _build_ui(self):
        # ---------------- Buttons + Log (pinned at the bottom, always visible) ----------------
        # Packed first (with side="bottom") so they claim their space before
        # the scrollable region above claims the rest of the window.
        btn_frame = ttk.Frame(self, padding=8)
        btn_frame.pack(side="bottom", fill="x")
        ttk.Button(btn_frame, text="Preview Job Count", command=self._on_preview).pack(side="left")
        self.run_btn = ttk.Button(btn_frame, text="Run Survey", command=self._on_run)
        self.run_btn.pack(side="left", padx=8)
        self.stop_btn = ttk.Button(btn_frame, text="Stop After Current Job",
                                    command=self._on_stop, state="disabled")
        self.stop_btn.pack(side="left")
        ttk.Button(btn_frame, text="Export CSV", command=self._on_export_csv).pack(side="left", padx=8)

        log_frame = ttk.LabelFrame(self, text="Log", padding=4)
        log_frame.pack(side="bottom", fill="both", expand=True, padx=8, pady=(0, 4))
        self.log_text = scrolledtext.ScrolledText(log_frame, height=8, state="disabled", wrap="word")
        self.log_text.pack(fill="both", expand=True)

        # ---------------- Scrollable region for all survey/parameter panels ----------------
        # Everything below lives inside this canvas so the window can stay a
        # reasonable, fixed height regardless of how many sections are added.
        canvas_container = ttk.Frame(self)
        canvas_container.pack(side="top", fill="both", expand=True)

        canvas = tk.Canvas(canvas_container, highlightthickness=0)
        vscroll = ttk.Scrollbar(canvas_container, orient="vertical", command=canvas.yview)
        canvas.configure(yscrollcommand=vscroll.set)
        vscroll.pack(side="right", fill="y")
        canvas.pack(side="left", fill="both", expand=True)

        scroll_frame = ttk.Frame(canvas)
        canvas_window = canvas.create_window((0, 0), window=scroll_frame, anchor="nw")

        def _on_frame_configure(event):
            canvas.configure(scrollregion=canvas.bbox("all"))

        scroll_frame.bind("<Configure>", _on_frame_configure)

        def _on_canvas_configure(event):
            canvas.itemconfig(canvas_window, width=event.width)

        canvas.bind("<Configure>", _on_canvas_configure)

        def _on_mousewheel(event):
            if getattr(event, "num", None) == 4:
                canvas.yview_scroll(-1, "units")
            elif getattr(event, "num", None) == 5:
                canvas.yview_scroll(1, "units")
            else:
                delta = getattr(event, "delta", 0)
                if delta:
                    canvas.yview_scroll(int(-1 * (delta / 120)), "units")

        # Bound on the canvas itself (entered/left) rather than bind_all, so
        # scrolling elsewhere in the app (e.g. inside the log pane) isn't hijacked.
        canvas.bind("<Enter>", lambda e: (
            canvas.bind_all("<MouseWheel>", _on_mousewheel),
            canvas.bind_all("<Button-4>", _on_mousewheel),
            canvas.bind_all("<Button-5>", _on_mousewheel),
        ))
        canvas.bind("<Leave>", lambda e: (
            canvas.unbind_all("<MouseWheel>"),
            canvas.unbind_all("<Button-4>"),
            canvas.unbind_all("<Button-5>"),
        ))

        top = ttk.Frame(scroll_frame, padding=8)
        top.pack(fill="x")

        ttk.Label(top, text="Version:").grid(row=0, column=0, sticky="w")
        self.version_var = tk.StringVar(value="MRT1")
        version_box = ttk.Combobox(top, textvariable=self.version_var, state="readonly",
                                    width=11, values=["MRT1", "MRT2", "MRT2-Torch"])
        version_box.grid(row=0, column=1, padx=4)
        version_box.bind("<<ComboboxSelected>>", lambda e: self._on_version_change())

        ttk.Label(top, text="Variant/size:").grid(row=0, column=2, sticky="w")
        self.variant_var = tk.StringVar(value=MRT1Backend.SIZES[0])
        self.variant_box = ttk.Combobox(top, textvariable=self.variant_var, state="readonly",
                                         width=12, values=MRT1Backend.SIZES)
        self.variant_box.grid(row=0, column=3, padx=4)

        self.deterministic_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(top, text="Deterministic", variable=self.deterministic_var).grid(
            row=0, column=4, padx=8)

        ttk.Label(top, text="Output dir:").grid(row=1, column=0, sticky="w", pady=(6, 0))
        self.output_dir_var = tk.StringVar(value=os.path.join(os.getcwd(), "survey_output"))
        ttk.Entry(top, textvariable=self.output_dir_var, width=48).grid(
            row=1, column=1, columnspan=3, sticky="w", pady=(6, 0))
        ttk.Button(top, text="Browse...", command=self._browse_output_dir).grid(
            row=1, column=4, pady=(6, 0))

        self.load_btn = ttk.Button(top, text="Load Model", command=self._on_load_model)
        self.load_btn.grid(row=1, column=5, padx=8, pady=(6, 0))
        self.model_status_var = tk.StringVar(value="No model loaded.")
        ttk.Label(top, textvariable=self.model_status_var, foreground="gray").grid(
            row=2, column=0, columnspan=6, sticky="w", pady=(2, 0))

        self.skip_existing_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(top, text="Skip jobs whose output file already exists",
                         variable=self.skip_existing_var).grid(
            row=3, column=0, columnspan=4, sticky="w", pady=(4, 0))

        # ---------------- General ----------------
        general_frame = ttk.LabelFrame(scroll_frame, text="General", padding=8)
        general_frame.pack(fill="x", padx=8, pady=6)

        self.prompt_row = SweepRow(general_frame, "Text prompt", str, "", "fixed",
                                    modes=("fixed", "list"))
        self.prompt_row.pack(fill="x", pady=2)

        self.temp_row = SweepRow(general_frame, "Temperature", float,
                                  str(MRT1Backend.DEFAULT_TEMPERATURE), "fixed")
        self.temp_row.pack(fill="x", pady=2)

        self.topk_row = SweepRow(general_frame, "Top-k", int, "40", "fixed")
        self.topk_row.pack(fill="x", pady=2)

        self.guidance_row = SweepRow(general_frame, "Guidance", float,
                                      str(MRT1Backend.DEFAULT_GUIDANCE), "fixed")
        self.guidance_row.pack(fill="x", pady=2)

        self.seed_row = SweepRow(general_frame, "Seed", int, "0", "fixed")
        self.seed_row.pack(fill="x", pady=2)

        self.chunks_row = SweepRow(general_frame, "Num chunks", int, "20", "fixed")
        self.chunks_row.pack(fill="x", pady=2)

        frames_frame = ttk.Frame(general_frame)
        frames_frame.pack(fill="x", pady=2)
        ttk.Label(frames_frame, text="frames/chunk", width=14, anchor="w").pack(side="left")
        self.frames_var = tk.StringVar(value=str(MRT2Backend.FRAMES_PER_CHUNK_DEFAULT))
        self.frames_entry = ttk.Entry(frames_frame, textvariable=self.frames_var, width=8)
        self.frames_entry.pack(side="left")
        ttk.Label(frames_frame, text="  (MRT2/MRT2-Torch only; ignored when MIDI conditioning is on)",
                  foreground="gray").pack(side="left")

        self.crossfade_row = SweepRow(general_frame, "Crossfade", int, "4", "fixed")
        self.crossfade_row.pack(fill="x", pady=2)
        self.crossfade_hint_var = tk.StringVar(value="")
        ttk.Label(general_frame, textvariable=self.crossfade_hint_var,
                  foreground="gray").pack(anchor="w")

        self.scale_row = SweepRow(general_frame, "Global scale", float, "1.0", "fixed")
        self.scale_row.pack(fill="x", pady=2)
        ttk.Label(general_frame,
                  text="Multiplies the whole embedding before skews are added. "
                       "0 = same as Zero-out; -1 flips polarity; <1 attenuates; >1 amplifies. "
                       "Zero-out (in Single-skew, below) takes precedence when both apply to a job.",
                  foreground="gray", wraplength=780, justify="left").pack(anchor="w")

        # ---------------- Single-skew ----------------
        sweep_container = ttk.LabelFrame(scroll_frame, text="Single-skew", padding=8)
        sweep_container.pack(fill="x", padx=8, pady=6)

        self.include_skew_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(sweep_container, text="Apply embedding-dimension skew",
                         variable=self.include_skew_var).pack(anchor="w")

        self.dim_row = SweepRow(sweep_container, "Dimension", int, "0", "range")
        self.dim_row.start_var.set("0")
        self.dim_row.end_var.set("768")
        self.dim_row.step_var.set("1")
        self.dim_row.pack(fill="x", pady=2)

        self.mag_row = SweepRow(sweep_container, "Magnitude", float, "10", "list")
        self.mag_row.list_var.set("5, -5, 10, -10, 20, -20")
        self.mag_row.pack(fill="x", pady=2)

        zo_frame = ttk.Frame(sweep_container)
        zo_frame.pack(fill="x", pady=2)
        ttk.Label(zo_frame, text="Zero-out", width=14, anchor="w").pack(side="left")
        self.zo_true_var = tk.BooleanVar(value=False)
        self.zo_false_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(zo_frame, text="True (zero base embedding)", variable=self.zo_true_var,
                         command=self._update_zero_out_state).pack(side="left")
        ttk.Checkbutton(zo_frame, text="False (keep base embedding)", variable=self.zo_false_var,
                         command=self._update_zero_out_state).pack(side="left")

        # ---------------- Multi-skew (combine several dimensions per job) ----------------
        multiskew_frame = ttk.LabelFrame(
            scroll_frame, text="Multi-skew (combine several dimensions in one job — "
                       "independent of the single Dimension/Magnitude sweep above)",
            padding=8)
        multiskew_frame.pack(fill="x", padx=8, pady=(0, 6))

        self.include_multiskew_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(multiskew_frame, text="Apply multi-skew combination(s)",
                         variable=self.include_multiskew_var,
                         command=self._update_multiskew_enabled).pack(anchor="w")

        list_row = ttk.Frame(multiskew_frame)
        list_row.pack(fill="x", pady=2)
        ttk.Label(list_row, text="Skew list", width=14, anchor="w").pack(side="left")
        self.multiskew_list_var = tk.StringVar(value="")
        self.multiskew_list_entry = ttk.Entry(list_row, textvariable=self.multiskew_list_var, width=50)
        self.multiskew_list_entry.pack(side="left")
        ttk.Label(multiskew_frame, text="e.g. 256+7, 573-12, 610+0.5, 644-0.25",
                  foreground="gray").pack(anchor="w")

        mode_row = ttk.Frame(multiskew_frame)
        mode_row.pack(fill="x", pady=2)
        self.multiskew_mode_row = mode_row
        ttk.Label(mode_row, text="Mode", width=14, anchor="w").pack(side="left")
        self.multiskew_mode_var = tk.StringVar(value="concurrent")
        self.multiskew_mode_box = ttk.Combobox(
            mode_row, textvariable=self.multiskew_mode_var, state="readonly",
            width=12, values=["concurrent", "groups"])
        self.multiskew_mode_box.pack(side="left")
        self.multiskew_mode_box.bind("<<ComboboxSelected>>", lambda e: self._refresh_multiskew_mode())

        self.multiskew_n_row = ttk.Frame(multiskew_frame)
        ttk.Label(self.multiskew_n_row, text="Group size (n)", width=14, anchor="w").pack(side="left")
        self.multiskew_n_var = tk.StringVar(value="2")
        self.multiskew_n_entry = ttk.Entry(self.multiskew_n_row, textvariable=self.multiskew_n_var, width=6)
        self.multiskew_n_entry.pack(side="left")

        ttk.Label(multiskew_frame,
                  text="Concurrent: every listed skew applied together in every job.  "
                       "Groups of n: every n-way combination from the list is its own job "
                       "(combinations that would skew the same dimension twice are skipped).",
                  foreground="gray", wraplength=780, justify="left").pack(anchor="w", pady=(4, 0))

        # ---------------- Prompt interpolation / extrapolation ----------------
        interp_frame = ttk.LabelFrame(
            scroll_frame, text="Prompt interpolation / extrapolation", padding=8)
        interp_frame.pack(fill="x", padx=8, pady=(0, 6))

        self.include_interp_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(interp_frame, text="Enable prompt interpolation/extrapolation",
                         variable=self.include_interp_var,
                         command=self._update_interp_enabled).pack(anchor="w")

        self.prompt_b_row = SweepRow(interp_frame, "Prompt B", str, "", "fixed",
                                      modes=("fixed", "list"))
        self.prompt_b_row.pack(fill="x", pady=2)

        self.alpha_row = SweepRow(interp_frame, "Alpha", float, "0.5", "fixed")
        self.alpha_row.pack(fill="x", pady=2)

        ttk.Label(interp_frame,
                  text="style = (1 - alpha) * A + alpha * B.  alpha=0 -> pure A, alpha=1 -> pure B. "
                       "Values outside [0, 1] extrapolate past B or away from it "
                       "(e.g. exaggerate what distinguishes A from B). Leave B empty to "
                       "extrapolate a single prompt away from neutral.",
                  foreground="gray", wraplength=780, justify="left").pack(anchor="w", pady=(4, 0))

        # ---------------- Starting point (MRT1 and MRT2-Torch) ----------------
        start_frame = ttk.LabelFrame(scroll_frame, text="Starting point (MRT1, MRT2-Torch)", padding=8)
        start_frame.pack(fill="x", padx=8, pady=(0, 6))

        self.include_start_point_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(start_frame, text="Use starting point", variable=self.include_start_point_var,
                         command=self._update_start_point_enabled).pack(anchor="w")

        start_source_row = ttk.Frame(start_frame)
        start_source_row.pack(fill="x", pady=2)
        ttk.Label(start_source_row, text="Source", width=14, anchor="w").pack(side="left")
        self.start_source_mode_var = tk.StringVar(value="single")
        self.start_source_box = ttk.Combobox(
            start_source_row, textvariable=self.start_source_mode_var, state="readonly",
            width=10, values=["single", "folder"])
        self.start_source_box.pack(side="left")
        self.start_source_box.bind("<<ComboboxSelected>>", lambda e: self._update_start_point_enabled())

        start_path_row = ttk.Frame(start_frame)
        start_path_row.pack(fill="x", pady=2)
        ttk.Label(start_path_row, text="Path", width=14, anchor="w").pack(side="left")
        self.start_path_var = tk.StringVar(value="")
        self.start_path_entry = ttk.Entry(start_path_row, textvariable=self.start_path_var, width=44)
        self.start_path_entry.pack(side="left")
        self.start_browse_btn = ttk.Button(start_path_row, text="Browse...",
                                            command=self._browse_start_point_path)
        self.start_browse_btn.pack(side="left", padx=4)

        start_mode_row = ttk.Frame(start_frame)
        start_mode_row.pack(fill="x", pady=2)
        ttk.Label(start_mode_row, text="Mode", width=14, anchor="w").pack(side="left")
        self.start_mode_var = tk.StringVar(value=START_POINT_MODE_LABELS["head"])
        self.start_mode_box = ttk.Combobox(
            start_mode_row, textvariable=self.start_mode_var, state="readonly",
            width=16, values=list(START_POINT_MODE_LABELS.values()))
        self.start_mode_box.pack(side="left")
        self.start_mode_box.bind("<<ComboboxSelected>>", lambda e: self._update_start_point_enabled())
        ttk.Label(start_mode_row, text="  Custom time (s)").pack(side="left", padx=(10, 0))
        self.start_time_var = tk.StringVar(value="")
        self.start_time_entry = ttk.Entry(start_mode_row, textvariable=self.start_time_var, width=8)
        self.start_time_entry.pack(side="left", padx=(4, 0))
        ttk.Label(start_mode_row, text="  Duration (s, MRT2-Torch)").pack(side="left", padx=(10, 0))
        self.start_point_duration_var = tk.StringVar(value="8.0")
        self.start_point_duration_entry = ttk.Entry(
            start_mode_row, textvariable=self.start_point_duration_var, width=6)
        self.start_point_duration_entry.pack(side="left", padx=(4, 0))

        ttk.Label(start_frame,
                  text="MRT1: seeds the 10-second rolling audio context from a slice of the "
                       "source file (context_tokens), so generation continues from that point "
                       "instead of from silence — 'Start of source' and 'End of source' use the "
                       "first/last 10s of the file, 'At custom time' uses the 10s immediately "
                       "preceding the given time; Duration is ignored (MRT1's window is always "
                       "10s). MRT2-Torch: seeds the model's KV cache from a slice of the source "
                       "file (prefill_f() — confirmed working: a prefilled continuation is "
                       "audibly influenced by the seed audio, unlike an unprefilled one), where "
                       "Duration sets how much audio to use (default 8s; the receptive field is "
                       "~19.7s and quality reportedly holds up to ~60s of seed audio, per the "
                       "model's own MLX export notes); source audio at any sample rate is "
                       "accepted and resampled automatically as needed. Shorter sources (or "
                       "times near the start) simply give the model less context to work with. "
                       "Folder mode surveys every audio file in the folder as its own sweep "
                       "axis. Not supported on the JAX MRT2 backend.",
                  foreground="gray", wraplength=780, justify="left").pack(anchor="w", pady=(4, 0))


        # ---------------- Style source (any version) ----------------
        style_audio_frame = ttk.LabelFrame(
            scroll_frame, text="Style source (audio or CSV embedding — any version)",
            padding=8)
        style_audio_frame.pack(fill="x", padx=8, pady=(0, 6))

        self.include_style_audio_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(style_audio_frame, text="Override Text prompt above with an external source",
                         variable=self.include_style_audio_var,
                         command=self._update_style_audio_enabled).pack(anchor="w")

        style_audio_type_row = ttk.Frame(style_audio_frame)
        style_audio_type_row.pack(fill="x", pady=2)
        ttk.Label(style_audio_type_row, text="Source type", width=14, anchor="w").pack(side="left")
        self.style_audio_source_type_var = tk.StringVar(value="Audio file")
        self.style_audio_type_box = ttk.Combobox(
            style_audio_type_row, textvariable=self.style_audio_source_type_var, state="readonly",
            width=14, values=["Audio file", "CSV embedding"])
        self.style_audio_type_box.pack(side="left")
        self.style_audio_type_box.bind(
            "<<ComboboxSelected>>", lambda e: self._update_style_audio_enabled())

        self.style_audio_tether_var = tk.BooleanVar(value=False)
        self.style_audio_tether_check = ttk.Checkbutton(
            style_audio_frame,
            text="Tether to starting point (same file, same window; audio only; MRT1/MRT2-Torch)",
            variable=self.style_audio_tether_var, command=self._update_style_audio_enabled)
        self.style_audio_tether_check.pack(anchor="w")

        style_audio_source_row = ttk.Frame(style_audio_frame)
        style_audio_source_row.pack(fill="x", pady=2)
        ttk.Label(style_audio_source_row, text="Source", width=14, anchor="w").pack(side="left")
        self.style_audio_source_mode_var = tk.StringVar(value="single")
        self.style_audio_source_box = ttk.Combobox(
            style_audio_source_row, textvariable=self.style_audio_source_mode_var, state="readonly",
            width=10, values=["single", "folder"])
        self.style_audio_source_box.pack(side="left")
        self.style_audio_source_box.bind(
            "<<ComboboxSelected>>", lambda e: self._update_style_audio_enabled())

        style_audio_path_row = ttk.Frame(style_audio_frame)
        style_audio_path_row.pack(fill="x", pady=2)
        ttk.Label(style_audio_path_row, text="Path", width=14, anchor="w").pack(side="left")
        self.style_audio_path_var = tk.StringVar(value="")
        self.style_audio_path_entry = ttk.Entry(
            style_audio_path_row, textvariable=self.style_audio_path_var, width=44)
        self.style_audio_path_entry.pack(side="left")
        self.style_audio_browse_btn = ttk.Button(
            style_audio_path_row, text="Browse...", command=self._browse_style_audio_path)
        self.style_audio_browse_btn.pack(side="left", padx=4)

        style_audio_mode_row = ttk.Frame(style_audio_frame)
        style_audio_mode_row.pack(fill="x", pady=2)
        ttk.Label(style_audio_mode_row, text="Mode", width=14, anchor="w").pack(side="left")
        self.style_audio_mode_var = tk.StringVar(value=START_POINT_MODE_LABELS["head"])
        self.style_audio_mode_box = ttk.Combobox(
            style_audio_mode_row, textvariable=self.style_audio_mode_var, state="readonly",
            width=16, values=list(START_POINT_MODE_LABELS.values()))
        self.style_audio_mode_box.pack(side="left")
        self.style_audio_mode_box.bind(
            "<<ComboboxSelected>>", lambda e: self._update_style_audio_enabled())
        ttk.Label(style_audio_mode_row, text="  Custom time (s)").pack(side="left", padx=(10, 0))
        self.style_audio_time_var = tk.StringVar(value="")
        self.style_audio_time_entry = ttk.Entry(
            style_audio_mode_row, textvariable=self.style_audio_time_var, width=8)
        self.style_audio_time_entry.pack(side="left", padx=(4, 0))
        ttk.Label(style_audio_mode_row, text="  Duration (s)").pack(side="left", padx=(10, 0))
        self.style_audio_duration_var = tk.StringVar(value="10.0")
        self.style_audio_duration_entry = ttk.Entry(
            style_audio_mode_row, textvariable=self.style_audio_duration_var, width=6)
        self.style_audio_duration_entry.pack(side="left", padx=(4, 0))

        ttk.Label(style_audio_frame,
                  text="Audio file (any version): embeds a slice of the source into the "
                       "model's style-conditioning space in place of the Text prompt above. "
                       "MRT1/MRT2 (JAX): model.embed_style() accepts audio directly and pools it "
                       "into a single style vector, the same way it does for text. MRT2-Torch: "
                       "model.processor routes a (samples, sample_rate) pair to MusicCoCa's audio "
                       "tower the same way — confirmed working via a standalone probe script "
                       "before being wired in here (ranks plausible genre words highest by "
                       "similarity, and produces audibly-influenced continuations vs. a "
                       "text-styled control); source audio at any sample rate is accepted and "
                       "resampled automatically as needed. Duration controls how much audio is "
                       "pooled over. Tethering ignores the settings above and instead reuses the "
                       "starting point's own file and window exactly, so the continuation is "
                       "guided by a style read from the same audio it's continuing — requires "
                       "'Use starting point' too, only applies to an audio source, and therefore "
                       "needs a version with starting-point support (MRT1 or MRT2-Torch, not JAX "
                       "MRT2). CSV embedding (any version): imports an arbitrary 768-value CSV "
                       "directly as the style embedding, skipping the embedding step entirely — "
                       "for externally computed or hand-crafted embeddings (mode/time/duration/"
                       "tethering don't apply, since a raw embedding has no time window). Folder "
                       "mode (when not tethered) surveys every file as its own sweep axis.",
                  foreground="gray", wraplength=780, justify="left").pack(anchor="w", pady=(4, 0))


        # ---------------- MIDI conditioning (MRT2 / MRT2-Torch only) ----------------
        midi_frame = ttk.LabelFrame(scroll_frame, text="MIDI conditioning (MRT2 / MRT2-Torch only)",
                                     padding=8)
        midi_frame.pack(fill="x", padx=8, pady=(0, 6))

        self.include_midi_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(midi_frame, text="Use MIDI conditioning", variable=self.include_midi_var,
                         command=self._update_midi_enabled).pack(anchor="w")

        source_row = ttk.Frame(midi_frame)
        source_row.pack(fill="x", pady=2)
        ttk.Label(source_row, text="Source", width=14, anchor="w").pack(side="left")
        self.midi_source_mode_var = tk.StringVar(value="single")
        self.midi_source_box = ttk.Combobox(
            source_row, textvariable=self.midi_source_mode_var, state="readonly",
            width=10, values=["single", "folder"])
        self.midi_source_box.pack(side="left")
        self.midi_source_box.bind("<<ComboboxSelected>>", lambda e: self._update_midi_enabled())

        path_row = ttk.Frame(midi_frame)
        path_row.pack(fill="x", pady=2)
        ttk.Label(path_row, text="Path", width=14, anchor="w").pack(side="left")
        self.midi_path_var = tk.StringVar(value="")
        self.midi_path_entry = ttk.Entry(path_row, textvariable=self.midi_path_var, width=44)
        self.midi_path_entry.pack(side="left")
        self.midi_browse_btn = ttk.Button(path_row, text="Browse...", command=self._browse_midi_path)
        self.midi_browse_btn.pack(side="left", padx=4)

        params_row = ttk.Frame(midi_frame)
        params_row.pack(fill="x", pady=2)
        ttk.Label(params_row, text="Duration (s)", width=14, anchor="w").pack(side="left")
        self.midi_duration_var = tk.StringVar(value="full")
        self.midi_duration_entry = ttk.Entry(params_row, textvariable=self.midi_duration_var, width=8)
        self.midi_duration_entry.pack(side="left", padx=(0, 12))
        ttk.Label(params_row, text="Start time (s)").pack(side="left")
        self.midi_start_time_var = tk.StringVar(value="0.0")
        self.midi_start_time_entry = ttk.Entry(params_row, textvariable=self.midi_start_time_var, width=8)
        self.midi_start_time_entry.pack(side="left", padx=(4, 12))
        ttk.Label(params_row, text="Onset window (frames)").pack(side="left")
        self.midi_onset_window_var = tk.StringVar(value="1")
        self.midi_onset_window_entry = ttk.Entry(
            params_row, textvariable=self.midi_onset_window_var, width=6)
        self.midi_onset_window_entry.pack(side="left", padx=(4, 0))

        free_row = ttk.Frame(midi_frame)
        free_row.pack(fill="x", pady=2)
        self.midi_use_free_token_var = tk.BooleanVar(value=False)
        self.midi_free_check = ttk.Checkbutton(
            free_row, text="Use 'free' token for sustained notes (looser sync)",
            variable=self.midi_use_free_token_var)
        self.midi_free_check.pack(anchor="w")

        ttk.Label(midi_frame,
                  text="Folder mode surveys every .mid/.midi file in the folder as its own sweep "
                       "axis, combined with everything else. Requires 'pip install pretty_midi'. "
                       "Duration 'full' uses the whole file. When enabled, Num chunks and "
                       "frames/chunk (in General, above) are ignored — clip length is set by the "
                       "MIDI data (or Duration) instead, generated frame-by-frame. The 'free' token "
                       "choice is recorded in the output filename so runs with and without it don't "
                       "collide under Skip-existing.",
                  foreground="gray", wraplength=780, justify="left").pack(anchor="w", pady=(4, 4))

        self.cfg_notes_row = SweepRow(midi_frame, "cfg_notes", float, "1.0", "fixed")
        self.cfg_notes_row.pack(fill="x", pady=2)
        self.cfg_drums_row = SweepRow(midi_frame, "cfg_drums", float, "1.0", "fixed")
        self.cfg_drums_row.pack(fill="x", pady=2)
        self.cfg_range_hint_var = tk.StringVar(value="")
        ttk.Label(midi_frame, textvariable=self.cfg_range_hint_var,
                  foreground="gray", wraplength=780, justify="left").pack(anchor="w", pady=(2, 0))

        self._on_version_change()
        self._update_zero_out_state()
        self._refresh_multiskew_mode()
        self._update_multiskew_enabled()
        self._update_interp_enabled()
        self._update_start_point_enabled()
        self._update_midi_enabled()

    # ---------------- callbacks ----------------

    def _on_version_change(self):
        version = self.version_var.get()
        backend_cls = BACKENDS[version]
        sizes = backend_cls.SIZES
        self.variant_box["values"] = sizes
        self.variant_var.set(sizes[0])
        is_v1 = version == "MRT1"

        # Temperature and Guidance defaults match each model's own defaults.
        self.temp_row.fixed_var.set(str(backend_cls.DEFAULT_TEMPERATURE))
        self.guidance_row.fixed_var.set(str(backend_cls.DEFAULT_GUIDANCE))

        # Crossfade only applies to MRT1; grey it out (rather than
        # hide it) for MRT2/MRT2-Torch so row order stays stable.
        self.crossfade_row.set_enabled(is_v1)
        self.crossfade_hint_var.set(
            "" if is_v1 else "Crossfade only applies to MRT1 and is ignored here.")

        # cfg_notes / cfg_drums / frames-per-chunk only apply to MRT2/MRT2-Torch.
        self.cfg_notes_row.set_enabled(not is_v1)
        self.cfg_drums_row.set_enabled(not is_v1)
        self.frames_entry.configure(state=("disabled" if is_v1 else "normal"))

        # Valid cfg_notes/cfg_drums ranges differ between the JAX and
        # PyTorch backends (checked against each backend's own clamping),
        # so this hint is backend-specific rather than a single static note.
        if version == "MRT2":
            self.cfg_range_hint_var.set(
                "CFG weights on the notes/drums conditioning above; only take effect "
                "when MIDI conditioning is enabled. Valid range (JAX MRT2): cfg_notes "
                "0.0-8.0 (steps of 0.2), cfg_drums 0.0-8.0 (steps of 1.0).")
        elif version == "MRT2-Torch":
            self.cfg_range_hint_var.set(
                "CFG weights on the notes/drums conditioning above; only take effect "
                "when MIDI conditioning is enabled. Valid range (PyTorch port): "
                "cfg_notes -1.0-7.0 (steps of 0.2), cfg_drums -1.0-7.0 (steps of 1.0).")
        else:
            self.cfg_range_hint_var.set(
                "CFG weights on the notes/drums conditioning above; only take effect "
                "when MIDI conditioning is enabled (MRT2 or MRT2-Torch).")

        # MIDI conditioning is MRT2/MRT2-Torch only; re-evaluate its enabled
        # state (and the knock-on effect on Num chunks / frames-per-chunk) too.
        self._update_midi_enabled()

        # Starting point is MRT1/MRT2-Torch only; re-evaluate its enabled state too.
        self._update_start_point_enabled()

        self.backend = None
        self.model_status_var.set("No model loaded.")

    def _update_zero_out_state(self):
        # If the survey includes any zero-out jobs, global scale is
        # irrelevant to those jobs (the embedding is zeroed before it
        # would apply), so grey it out to make that clear. Re-enabled once
        # "True" is unchecked. Text prompt greying is handled jointly with
        # style-from-audio via _update_prompt_row_enabled(), since either
        # one alone is reason enough to grey it out.
        self.scale_row.set_enabled(not self.zo_true_var.get())
        self._update_prompt_row_enabled()

    def _update_prompt_row_enabled(self):
        # The Text prompt row matters only when style actually comes from
        # typed text: not when the embedding is zeroed out, and not when
        # style-from-audio is overriding it. Both callbacks defer to this
        # single method so they can't fight over the row's state.
        zero_active = self.zo_true_var.get()
        style_audio_active = self.include_style_audio_var.get()
        self.prompt_row.set_enabled(not zero_active and not style_audio_active)

    def _refresh_multiskew_mode(self):
        if self.multiskew_mode_var.get() == "groups":
            self.multiskew_n_row.pack(fill="x", pady=2, after=self.multiskew_mode_row)
        else:
            self.multiskew_n_row.pack_forget()

    def _update_multiskew_enabled(self):
        enabled = self.include_multiskew_var.get()
        state = "normal" if enabled else "disabled"
        self.multiskew_list_entry.configure(state=state)
        self.multiskew_mode_box.configure(state=("readonly" if enabled else "disabled"))
        self.multiskew_n_entry.configure(state=state)

    def _update_interp_enabled(self):
        enabled = self.include_interp_var.get()
        self.prompt_b_row.set_enabled(enabled)
        self.alpha_row.set_enabled(enabled)

    def _update_midi_enabled(self):
        is_mrt2_like = self.version_var.get() in MRT2_LIKE_VERSIONS
        active = self.include_midi_var.get() and is_mrt2_like
        state = "normal" if active else "disabled"
        self.midi_source_box.configure(state=("readonly" if active else "disabled"))
        self.midi_path_entry.configure(state=state)
        self.midi_browse_btn.configure(state=state)
        self.midi_duration_entry.configure(state=state)
        self.midi_start_time_entry.configure(state=state)
        self.midi_onset_window_entry.configure(state=state)
        self.midi_free_check.configure(state=state)

        # Clip length is dictated by the MIDI data (or Duration) instead
        # of Num chunks / frames-per-chunk when MIDI conditioning is active.
        self.chunks_row.set_enabled(not active)
        if is_mrt2_like:
            self.frames_entry.configure(state=("disabled" if active else "normal"))

    def _browse_midi_path(self):
        if self.midi_source_mode_var.get() == "single":
            path = filedialog.askopenfilename(
                filetypes=[("MIDI files", "*.mid *.midi"), ("All files", "*.*")])
        else:
            path = filedialog.askdirectory()
        if path:
            self.midi_path_var.set(path)

    def _update_start_point_enabled(self):
        is_mrt1 = self.version_var.get() == "MRT1"
        is_mrt2_torch = self.version_var.get() == "MRT2-Torch"
        active = self.include_start_point_var.get() and (is_mrt1 or is_mrt2_torch)
        state = "normal" if active else "disabled"
        self.start_source_box.configure(state=("readonly" if active else "disabled"))
        self.start_path_entry.configure(state=state)
        self.start_browse_btn.configure(state=state)
        self.start_mode_box.configure(state=("readonly" if active else "disabled"))
        at_custom_time = active and self.start_mode_var.get() == START_POINT_MODE_LABELS["attime"]
        self.start_time_entry.configure(state=("normal" if at_custom_time else "disabled"))
        # Duration is only meaningful for MRT2-Torch's prefill — MRT1's
        # window length is fixed by context_length_frames.
        duration_active = active and is_mrt2_torch
        self.start_point_duration_entry.configure(state=("normal" if duration_active else "disabled"))
        # Tethering's "requires starting point" constraint can change here too.
        self._update_style_audio_enabled()

    def _browse_start_point_path(self):
        if self.start_source_mode_var.get() == "single":
            path = filedialog.askopenfilename(
                filetypes=[("Audio files", "*.wav *.mp3 *.flac *.ogg *.aiff *.aif *.m4a"),
                           ("All files", "*.*")])
        else:
            path = filedialog.askdirectory()
        if path:
            self.start_path_var.set(path)

    def _update_style_audio_enabled(self):
        is_mrt1 = self.version_var.get() == "MRT1"
        is_mrt2_torch = self.version_var.get() == "MRT2-Torch"
        is_csv = self.style_audio_source_type_var.get() == "CSV embedding"
        # The checkbox and type dropdown are always available: style from
        # audio (or CSV) now works on any version — confirmed via
        # standalone probes for MRT2's embed_style() and MRT2-Torch's audio
        # tower before being wired in here; see project notes.
        active = self.include_style_audio_var.get()
        self.style_audio_type_box.configure(state=("readonly" if active else "disabled"))

        # Tethering reuses the starting point's time window, so — unlike
        # the general audio-source case above — it still needs a version
        # that actually has a starting point to reuse (MRT1 or
        # MRT2-Torch, not JAX MRT2); and it only ever applies to an audio
        # source, never CSV.
        tether_available = active and (is_mrt1 or is_mrt2_torch) and not is_csv
        self.style_audio_tether_check.configure(state=("normal" if tether_available else "disabled"))
        tethered = tether_available and self.style_audio_tether_var.get()

        # Both CSV and audio-file sources now work on any version.
        own_settings_active = active and not tethered
        own_state = "normal" if own_settings_active else "disabled"
        self.style_audio_source_box.configure(
            state=("readonly" if own_settings_active else "disabled"))
        self.style_audio_path_entry.configure(state=own_state)
        self.style_audio_browse_btn.configure(state=own_state)

        # Mode/custom-time/duration only apply to an audio source — a raw
        # CSV embedding has no time window to speak of.
        audio_settings_active = own_settings_active and not is_csv
        self.style_audio_mode_box.configure(
            state=("readonly" if audio_settings_active else "disabled"))
        at_custom_time = (
            audio_settings_active
            and self.style_audio_mode_var.get() == START_POINT_MODE_LABELS["attime"]
        )
        self.style_audio_time_entry.configure(state=("normal" if at_custom_time else "disabled"))
        self.style_audio_duration_entry.configure(
            state=("normal" if audio_settings_active else "disabled"))

        self._update_prompt_row_enabled()

    def _browse_style_audio_path(self):
        is_csv = self.style_audio_source_type_var.get() == "CSV embedding"
        if self.style_audio_source_mode_var.get() == "single":
            if is_csv:
                path = filedialog.askopenfilename(
                    filetypes=[("CSV files", "*.csv"), ("All files", "*.*")])
            else:
                path = filedialog.askopenfilename(
                    filetypes=[("Audio files", "*.wav *.mp3 *.flac *.ogg *.aiff *.aif *.m4a"),
                               ("All files", "*.*")])
        else:
            path = filedialog.askdirectory()
        if path:
            self.style_audio_path_var.set(path)

    def _browse_output_dir(self):
        d = filedialog.askdirectory()
        if d:
            self.output_dir_var.set(d)

    def _log(self, msg: str):
        self.log_queue.put(msg)

    def _drain_log_queue(self):
        try:
            while True:
                msg = self.log_queue.get_nowait()
                self.log_text.configure(state="normal")
                self.log_text.insert("end", msg + "\n")
                self.log_text.see("end")
                self.log_text.configure(state="disabled")
        except queue.Empty:
            pass
        self.after(150, self._drain_log_queue)

    def _on_load_model(self):
        version = self.version_var.get()
        variant = self.variant_var.get()
        deterministic = self.deterministic_var.get()
        self.load_btn.configure(state="disabled")
        self.model_status_var.set(f"Loading {version} ({variant})... this can take a while.")

        def worker():
            try:
                backend = BACKENDS[version](log=self._log)
                backend.load(variant, deterministic)
                self.backend = backend
                self.model_status_var.set(f"{version} ({variant}) loaded and ready.")
            except Exception:
                self._log(traceback.format_exc())
                self.model_status_var.set("Model load FAILED — see log.")
                messagebox.showerror("Model load failed",
                                      "See the log pane for the full traceback.")
            finally:
                self.load_btn.configure(state="normal")

        threading.Thread(target=worker, daemon=True).start()

    def _gather_config(self) -> SurveyConfig:
        zero_out_values = []
        if self.zo_true_var.get():
            zero_out_values.append(1)
        if self.zo_false_var.get():
            zero_out_values.append(0)
        if not zero_out_values:
            raise ValueError("Select at least one Zero-out option (True and/or False).")

        extra = dict(frames_per_chunk=self.frames_var.get())

        multi_skew_n = None
        if self.include_multiskew_var.get() and self.multiskew_mode_var.get() == "groups":
            n_str = self.multiskew_n_var.get().strip()
            if not n_str:
                raise ValueError("Group size (n) is required when using 'Groups of n' mode.")
            try:
                multi_skew_n = int(n_str)
            except ValueError:
                raise ValueError(f"Group size (n) must be an integer, got {n_str!r}.")

        return SurveyConfig(
            version=self.version_var.get(),
            variant=self.variant_var.get(),
            deterministic=self.deterministic_var.get(),
            output_dir=self.output_dir_var.get(),
            include_skew=self.include_skew_var.get(),
            dimension_spec=self.dim_row.spec(),
            magnitude_spec=self.mag_row.spec(),
            prompt_spec=self.prompt_row.spec(),
            temperature_spec=self.temp_row.spec(),
            topk_spec=self.topk_row.spec(),
            guidance_spec=self.guidance_row.spec(),
            seed_spec=self.seed_row.spec(),
            num_chunks_spec=self.chunks_row.spec(),
            crossfade_spec=self.crossfade_row.spec(),
            cfg_notes_spec=self.cfg_notes_row.spec(),
            cfg_drums_spec=self.cfg_drums_row.spec(),
            global_scale_spec=self.scale_row.spec(),
            zero_out_values=zero_out_values,
            include_multi_skew=self.include_multiskew_var.get(),
            multi_skew_list_str=self.multiskew_list_var.get(),
            multi_skew_mode=self.multiskew_mode_var.get(),
            multi_skew_n=multi_skew_n,
            include_interp=self.include_interp_var.get(),
            prompt_b_spec=self.prompt_b_row.spec(),
            alpha_spec=self.alpha_row.spec(),
            skip_existing=self.skip_existing_var.get(),
            include_midi=self.include_midi_var.get(),
            midi_source_mode=self.midi_source_mode_var.get(),
            midi_path=self.midi_path_var.get(),
            midi_duration=self.midi_duration_var.get(),
            midi_start_time=self.midi_start_time_var.get(),
            midi_onset_window=self.midi_onset_window_var.get(),
            midi_use_free_token=self.midi_use_free_token_var.get(),
            include_start_point=self.include_start_point_var.get(),
            start_point_source_mode=self.start_source_mode_var.get(),
            start_point_path=self.start_path_var.get(),
            start_point_mode=START_POINT_MODE_VALUES[self.start_mode_var.get()],
            start_point_time=self.start_time_var.get(),
            start_point_duration=self.start_point_duration_var.get(),
            include_style_audio=self.include_style_audio_var.get(),
            style_audio_tether=self.style_audio_tether_var.get(),
            style_audio_source_type=(
                "csv" if self.style_audio_source_type_var.get() == "CSV embedding" else "audio"
            ),
            style_audio_source_mode=self.style_audio_source_mode_var.get(),
            style_audio_path=self.style_audio_path_var.get(),
            style_audio_mode=START_POINT_MODE_VALUES[self.style_audio_mode_var.get()],
            style_audio_time=self.style_audio_time_var.get(),
            style_audio_duration=self.style_audio_duration_var.get(),
            extra=extra,
        )

    def _on_preview(self):
        try:
            cfg = self._gather_config()
            jobs = build_job_list(cfg)
            messagebox.showinfo("Survey preview", f"This survey would run {len(jobs)} job(s).")
        except Exception as e:
            messagebox.showerror("Invalid configuration", str(e))

    def _on_run(self):
        if self.backend is None:
            messagebox.showerror("No model loaded", "Click 'Load Model' first.")
            return
        try:
            cfg = self._gather_config()
            jobs = build_job_list(cfg)
        except Exception as e:
            messagebox.showerror("Invalid configuration", str(e))
            return

        resume = False
        existing_state = load_state(cfg.output_dir)
        if existing_state is not None:
            fp = config_fingerprint(cfg)
            if existing_state.get("fingerprint") == fp:
                prior_jobs = existing_state.get("jobs", [])
                done_count = sum(1 for j in prior_jobs if j.get("status") == "done")
                if done_count > 0 and messagebox.askyesno(
                    "Resume survey?",
                    f"Found saved progress for this exact survey "
                    f"({done_count}/{len(prior_jobs)} jobs already done). Resume it?",
                ):
                    resume = True
            else:
                if not messagebox.askyesno(
                    "Existing progress found",
                    "This output folder has saved progress from a different survey "
                    "configuration. Starting a new survey here will overwrite it. Continue?",
                ):
                    return

        if not resume and len(jobs) > 200:
            if not messagebox.askyesno(
                "Large survey",
                f"This survey has {len(jobs)} jobs, which may take a very long time. Continue?",
            ):
                return

        self.runner = SurveyRunner(self.backend, cfg, log=self._log)
        self.run_btn.configure(state="disabled")
        self.stop_btn.configure(state="normal")

        def worker():
            try:
                self.runner.run(jobs, resume=resume)
            finally:
                self.run_btn.configure(state="normal")
                self.stop_btn.configure(state="disabled")

        self.run_thread = threading.Thread(target=worker, daemon=True)
        self.run_thread.start()

    def _on_stop(self):
        if self.runner:
            self.runner.stop_flag.set()
            self._log("Stop requested — will halt after the current job finishes.")

    def _on_export_csv(self):
        output_dir = self.output_dir_var.get()
        state = load_state(output_dir)
        if state is None or not state.get("jobs"):
            messagebox.showerror("No survey data",
                                  "No saved progress found in that output directory yet. "
                                  "Run a survey (or at least Preview + Run once) first.")
            return
        path = export_manifest_csv(output_dir, state["jobs"])
        self._log(f"Exported manifest to {path}")
        messagebox.showinfo("Exported", f"Manifest exported to:\n{path}")


def main():
    app = App()
    app.mainloop()


if __name__ == "__main__":
    main()
