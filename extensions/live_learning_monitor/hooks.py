"""
Hooks backing the Live Batch / per-file-loss UI feature, kept out of the core
codebase so upstream ai-toolkit updates never need to be re-applied. Instead
of monkey-patching core methods, this subscribes to the event bus in
toolkit/train_hooks.py; the core side is a handful of one-line emit() calls at
stable points (see that module's docstring for the event list). The only
exception is ui/src/components/JobLossGraph.tsx: the trained-image strip
syncing to hovering the real loss chart needs to reach into that chart's live
uPlot instance, which has no plugin/extension surface on the UI side.

Subscribed events:
  batch_start     -> write current_batch.json so the UI can show what the
                     trainer is about to train on
  step_end        -> report new VRAM peaks and rewrite current_batch.json with
                     each file's timestep/loss/difficulty for the step
  per_sample_loss -> append (step, file_path, loss, timestep, rel_loss, width,
                     height) rows to a `file_losses` table in the same
                     loss_log.db UILogger writes steps/metrics to
  log_finish      -> flush our writer

The rows go through UILogger's single connection to loss_log.db
(logger.connection / logger.write()) instead of a connection of our own, and the
"prune future steps on resume" pass lives in UILogger itself: it covers every
step-keyed table in the db, ours included, once we register_step_table() there.
One writer per process is what keeps lock contention with the UI's polling down
to one. The buffering stays ours; only the file and connection are shared.

This module is imported (and apply() runs) before any training starts: every
UI-created job is `job: extension`, which imports every package under
extensions/ during ExtensionJob.__init__.
"""
import json
import os
import time

import torch

from toolkit import train_hooks
from toolkit.print import print_acc
from toolkit.util.noise_normalizer import get_normalizer
from extensions_built_in.sd_trainer.SDTrainer import SDTrainer


# ---------------------------------------------------------------------------
# current_batch.json — lets the UI show what the trainer is looking at right
# now.
# ---------------------------------------------------------------------------

def _write_current_batch_status(trainer, batch, results=None):
    # results: {file_path: {timestep, loss, rel_loss, difficulty}} for this step,
    # only known after the step ran; the file is rewritten with them merged in
    try:
        batch_list = batch if isinstance(batch, list) else [batch]
        items = []
        for b in batch_list:
            if b is None:
                continue
            for file_item in b.file_items:
                items.append({
                    'path': file_item.path,
                    'caption': file_item.raw_caption,
                    'width': file_item.width,
                    'height': file_item.height,
                    # actual resolution this file gets cropped/resized to for
                    # training (post-bucketing), which can differ from the
                    # source file's width/height above.
                    'train_width': file_item.crop_width,
                    'train_height': file_item.crop_height,
                    'is_reg': bool(file_item.is_reg),
                    **((results or {}).get(file_item.path) or {}),
                })
        if not items:
            return
        status = {
            'step': trainer.step_num,
            'updated_at': time.time(),
            'trained': results is not None,
            'items': items,
        }
        save_root = trainer.save_root
        if not os.path.exists(save_root):
            os.makedirs(save_root, exist_ok=True)
        status_path = os.path.join(save_root, 'current_batch.json')
        tmp_path = status_path + '.tmp'
        with open(tmp_path, 'w') as f:
            json.dump(status, f)
        os.replace(tmp_path, status_path)
    except Exception as e:
        print_acc(f"[live_learning_monitor] could not write current batch status: {e}")


_vram_peak_seen = {'allocated': 0, 'reserved': 0}


def _report_vram_peak(trainer, batch):
    # Diagnostic: print a line whenever a step sets a new VRAM high-water mark,
    # with the train resolution(s) that caused it. "allocated" is what tensors
    # actually use; "reserved" is what PyTorch's caching allocator holds (what
    # Task Manager shows). A large gap between them means fragmentation from
    # varying bucket sizes rather than the model genuinely needing the memory.
    try:
        if not torch.cuda.is_available():
            return
        allocated = torch.cuda.max_memory_allocated()
        reserved = torch.cuda.max_memory_reserved()
        if allocated <= _vram_peak_seen['allocated'] and reserved <= _vram_peak_seen['reserved']:
            return
        _vram_peak_seen['allocated'] = max(allocated, _vram_peak_seen['allocated'])
        _vram_peak_seen['reserved'] = max(reserved, _vram_peak_seen['reserved'])
        batch_list = batch if isinstance(batch, list) else [batch]
        sizes = sorted({
            f"{f.crop_width}x{f.crop_height}"
            for b in batch_list if b is not None
            for f in b.file_items
        })
        total = torch.cuda.get_device_properties(0).total_memory
        gb = 1024 ** 3
        print_acc(
            f"\n[live_learning_monitor] new VRAM peak at step {trainer.step_num}: "
            f"allocated {allocated / gb:.1f} GB, reserved {reserved / gb:.1f} GB "
            f"of {total / gb:.1f} GB ({', '.join(sizes)})"
        )
    except Exception as e:
        print_acc(f"[live_learning_monitor] could not read VRAM stats: {e}")


def _on_batch_start(trainer, batch_list):
    # UI-driven trainers (SDTrainer / UITrainer / DiffusionTrainer) all
    # subclass SDTrainer; other process types are not our feature's target
    if not isinstance(trainer, SDTrainer) or not trainer.accelerator.is_main_process:
        return
    _write_current_batch_status(trainer, batch_list)


def _on_step_end(trainer, batch_list, loss_dict):
    if not isinstance(trainer, SDTrainer) or not trainer.accelerator.is_main_process:
        return
    _report_vram_peak(trainer, batch_list)
    writer = getattr(trainer.logger, '_live_learning_file_loss_writer', None)
    if writer is not None:
        _write_current_batch_status(trainer, batch_list, writer.step_results(trainer.step_num))


# ---------------------------------------------------------------------------
# Per-file loss: a raw (step, file_path, loss, timestep, rel_loss, width,
# height) row per training file per step.
# ---------------------------------------------------------------------------

class _FileLossWriter:
    def __init__(self, logger, norm, flush_every_n: int = 256, flush_every_secs: float = 0.25):
        # the run's UILogger: owns the db path and the one connection to it
        self.logger = logger
        self.log_file = logger.log_file
        self._con = None
        self._pending = []  # (step, file_path, loss, timestep, rel_loss, width, height)
        # shared with training_insights (toolkit.util.noise_normalizer); this
        # writer is the one consumer that updates it
        self._norm = norm
        # running mean rel_loss per file ("difficulty"), and the current step's rows
        self._difficulty = {}
        self._step_rows = {}
        self._step_rows_step = None
        self._flush_every_n = flush_every_n
        self._flush_every_secs = flush_every_secs
        self._last_flush = time.time()

    def _ensure_conn(self):
        if self._con is not None:
            return
        # write through the logger's connection: one writer per process for this
        # file, instead of one per feature competing for the same db lock
        con = self.logger.connection
        if con is None:
            return
        self._con = con
        self.logger.write(["""
            CREATE TABLE IF NOT EXISTS file_losses (
                step       INTEGER NOT NULL,
                file_path  TEXT NOT NULL,
                loss       REAL,
                PRIMARY KEY (step, file_path)
            );
        """,
            "CREATE INDEX IF NOT EXISTS idx_file_losses_path_step ON file_losses (file_path, step);",
        ], 'create the file_losses table')
        # databases from before timesteps were recorded
        columns = {row[1] for row in self._con.execute("PRAGMA table_info(file_losses);")}
        self.logger.write([
            f"ALTER TABLE file_losses ADD COLUMN {column} {kind};"
            for column, kind in (('timestep', 'REAL'), ('rel_loss', 'REAL'), ('width', 'INTEGER'), ('height', 'INTEGER'))
            if column not in columns
        ], 'add the newer file_losses columns')
        # seed the noise normaliser from the latest rows so a resumed run
        # doesn't spend its first steps warming up again
        rows = self._con.execute(
            "SELECT loss, timestep FROM file_losses WHERE timestep IS NOT NULL ORDER BY step DESC LIMIT 4000;"
        ).fetchall()
        if sum(self._norm.count) == 0:
            for loss, timestep in reversed(rows):
                self._norm.update(loss, timestep)
        for path, total, n in self._con.execute(
            "SELECT file_path, SUM(rel_loss), COUNT(rel_loss) FROM file_losses WHERE rel_loss IS NOT NULL GROUP BY file_path;"
        ).fetchall():
            self._difficulty[path] = [total, n]

    def add(self, file_path: str, loss: float, step: int, timestep=None, width=None, height=None):
        self._ensure_conn()
        loss = float(loss)
        rel = self._norm.update(loss, timestep)
        t = None if timestep is None else float(timestep)
        self._pending.append((int(step), file_path, loss, t, rel, width, height))
        if rel is not None:
            d = self._difficulty.setdefault(file_path, [0.0, 0])
            d[0] += rel
            d[1] += 1
        if self._step_rows_step != step:
            self._step_rows, self._step_rows_step = {}, step
        self._step_rows[file_path] = {'timestep': t, 'loss': loss, 'rel_loss': rel}
        now = time.time()
        if len(self._pending) >= self._flush_every_n or (now - self._last_flush) >= self._flush_every_secs:
            self.flush()

    def flush(self):
        if not self._pending or self._con is None:
            return
        wrote = self.logger.write([(
            "INSERT INTO file_losses(step, file_path, loss, timestep, rel_loss, width, height) "
            "VALUES(?, ?, ?, ?, ?, ?, ?) "
            "ON CONFLICT(step, file_path) DO UPDATE SET "
            "loss=excluded.loss, timestep=excluded.timestep, rel_loss=excluded.rel_loss, "
            "width=excluded.width, height=excluded.height;",
            list(self._pending),
        )], 'write the per-file losses')
        if not wrote:
            # stay buffered and try again on the next commit
            return
        self._pending.clear()
        self._last_flush = time.time()

    def step_results(self, step: int) -> dict:
        """What each file of `step` did: timestep, loss, rel_loss, and its usual
        difficulty (mean rel_loss so far), for the Live Batch view."""
        if self._step_rows_step != step:
            return {}
        out = {}
        for path, row in self._step_rows.items():
            d = self._difficulty.get(path)
            out[path] = {**row, 'difficulty': d[0] / d[1] if d and d[1] else None}
        return out

    def close(self):
        # flush our rows; the logger owns the connection and closes it
        self.flush()


def _get_writer(logger) -> _FileLossWriter:
    writer = getattr(logger, '_live_learning_file_loss_writer', None)
    if writer is None:
        writer = _FileLossWriter(logger, get_normalizer(logger))
        setattr(logger, '_live_learning_file_loss_writer', writer)
        # let the logger's single resume prune cover our table too
        logger.register_step_table('file_losses')
    return writer


def _on_per_sample_loss(trainer, batch, per_sample_loss, timesteps):
    # only the UI logger has a loss_log.db to write to
    logger = trainer.logger
    if getattr(logger, 'log_file', None) is None:
        return
    writer = _get_writer(logger)
    file_items = batch.file_items
    values = per_sample_loss.detach().float().cpu().tolist()
    # one timestep per sample (0..1000, higher = noisier), when it lines up
    steps_t = [None] * len(values)
    if timesteps is not None and timesteps.numel() == len(values):
        steps_t = timesteps.detach().float().cpu().flatten().tolist()
    for file_item, value, t in zip(file_items, values, steps_t):
        writer.add(
            file_item.path, value, trainer.step_num, timestep=t,
            # training resolution after bucketing, for difficulty per bucket
            width=getattr(file_item, 'crop_width', None),
            height=getattr(file_item, 'crop_height', None),
        )


def _on_log_finish(logger):
    writer = getattr(logger, '_live_learning_file_loss_writer', None)
    if writer is not None:
        writer.close()


def apply():
    train_hooks.subscribe('batch_start', _on_batch_start, name='live_learning_monitor.batch_start')
    train_hooks.subscribe('step_end', _on_step_end, name='live_learning_monitor.step_end')
    # training_insights subscribes to this with a lower priority so it can
    # hide caption-probe losses from us; has_listener() lets it know we exist
    train_hooks.subscribe('per_sample_loss', _on_per_sample_loss, name='live_learning_monitor.file_loss')
    train_hooks.subscribe('log_finish', _on_log_finish, name='live_learning_monitor.close')
