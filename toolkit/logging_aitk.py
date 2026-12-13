from typing import OrderedDict, Optional
from PIL import Image

from toolkit.config_modules import LoggingConfig
from toolkit import train_hooks
from toolkit.print import print_acc
import os
import sqlite3
import time
from typing import Any, Dict, List, Tuple


# Base logger class
# This class does nothing, it's just a placeholder
class EmptyLogger:
    def __init__(self, *args, **kwargs) -> None:
        pass

    # start logging the training
    def start(self):
        pass

    # collect the log to send
    def log(self, *args, **kwargs):
        pass

    # send the log
    def commit(self, step: Optional[int] = None):
        pass

    # log image
    def log_image(self, *args, **kwargs):
        pass

    # finish logging
    def finish(self):
        pass


# Wandb logger class
# This class logs the data to wandb
class WandbLogger(EmptyLogger):
    def __init__(self, project: str, run_name: str | None, config: OrderedDict) -> None:
        self.project = project
        self.run_name = run_name
        self.config = config

    def start(self):
        try:
            import wandb
        except ImportError:
            raise ImportError(
                "Failed to import wandb. Please install wandb by running `pip install wandb`"
            )

        # send the whole config to wandb
        run = wandb.init(project=self.project, name=self.run_name, config=self.config)
        self.run = run
        self._log = wandb.log  # log function
        self._image = wandb.Image  # image object

    def log(self, *args, **kwargs):
        # when commit is False, wandb increments the step,
        # but we don't want that to happen, so we set commit=False
        self._log(*args, **kwargs, commit=False)

    def commit(self, step: Optional[int] = None):
        # after overall one step is done, we commit the log
        # by log empty object with commit=True
        self._log({}, step=step, commit=True)

    def log_image(
        self,
        image: Image,
        id,  # sample index
        caption: str | None = None,  # positive prompt
        *args,
        **kwargs,
    ):
        # create a wandb image object and log it
        image = self._image(image, caption, *args, **kwargs)
        self._log({f"sample_{id}": image}, commit=False)

    def finish(self):
        self.run.finish()


class UILogger:
    """Writes the training log to a per-job sqlite db (loss_log.db).

    This class owns the *only* connection this process makes to that file, and
    every write to it - including tables other code owns (extensions register
    theirs with register_step_table()) - goes through write(), so there is a
    single writer per process instead of one connection per feature. The UI's
    file servers poll the same file read-only; with WAL plus a busy timeout
    that serialises cleanly, but a log write must still never take down a
    training run, so failures are retried with backoff and then only reported.
    """

    def __init__(
        self,
        log_file: str,
        flush_every_n: int = 256,
        flush_every_secs: float = 0.25,
        write_retries: int = 5,
    ) -> None:
        self.log_file = log_file
        self._log_to_commit: Dict[str, Any] = {}

        self._con: Optional[sqlite3.Connection] = None
        self._started = False

        self._step_counter = 0

        # buffered writes
        self._pending_steps: List[Tuple[int, float]] = []
        self._pending_metrics: List[
            Tuple[int, str, Optional[float], Optional[str]]
        ] = []
        self._pending_key_minmax: Dict[str, Tuple[int, int]] = {}

        self._flush_every_n = int(flush_every_n)
        self._flush_every_secs = float(flush_every_secs)
        self._last_flush = time.time()

        # step-keyed tables other code writes through this connection, pruned
        # together with steps/metrics when a run resumes below the logged step
        self._step_tables: List[str] = []

        self._write_retries = int(write_retries)
        self._write_warned = False

        self._first_commit_done = False

    # start logging the training
    def start(self):
        if self._started:
            return

        parent = os.path.dirname(os.path.abspath(self.log_file))
        if parent and not os.path.exists(parent):
            os.makedirs(parent, exist_ok=True)

        con = sqlite3.connect(self.log_file, timeout=30.0, isolation_level=None)
        con.execute("PRAGMA journal_mode=WAL;")
        con.execute("PRAGMA synchronous=NORMAL;")
        con.execute("PRAGMA temp_store=MEMORY;")
        con.execute("PRAGMA foreign_keys=ON;")
        con.execute("PRAGMA busy_timeout=30000;")

        self._con = con
        self.write(self._init_schema(), "create the log tables")

        self._started = True
        self._last_flush = time.time()

    # The single connection to loss_log.db. Other code in this process that has
    # rows for this file writes through here instead of opening its own, so one
    # writer per process contends with the UI readers rather than each other.
    @property
    def connection(self) -> Optional[sqlite3.Connection]:
        if self._con is None:
            self.start()
        return self._con

    # Declare a step-keyed table in this db (owned by another feature) so the
    # resume prune below covers it too. Call before the first commit of the run.
    def register_step_table(self, table: str) -> None:
        if not table.isidentifier():
            raise ValueError(f"invalid table name: {table!r}")
        if table not in self._step_tables:
            self._step_tables.append(table)

    # Run statements in one transaction on the single connection, retrying while
    # another process holds the db locked. `statements` is a list of SQL strings
    # or (sql, params) pairs, where params is either one parameter tuple or a
    # list of them for a batch.
    # Returns True when everything landed, False otherwise - never raises, and
    # callers keep their buffered rows so a retry can resend them.
    def write(self, statements: List[Any], description: str) -> bool:
        con = self.connection
        if con is None:
            return False

        delay = 0.1
        last_error: Optional[Exception] = None
        for attempt in range(max(1, self._write_retries)):
            try:
                # IMMEDIATE so we take the write lock up front instead of
                # promoting a read transaction mid-statement, which is the case
                # sqlite refuses to wait on (it reports "database is locked"
                # straight away and ignores busy_timeout)
                con.execute("BEGIN IMMEDIATE;")
                for statement in statements:
                    if isinstance(statement, str):
                        sql, params = statement, None
                    else:
                        sql, params = statement
                    if isinstance(params, list):
                        con.executemany(sql, params)
                    elif params:
                        con.execute(sql, params)
                    else:
                        con.execute(sql)
                con.execute("COMMIT;")
                return True
            except Exception as e:
                last_error = e
                try:
                    con.execute("ROLLBACK;")
                except Exception:
                    pass
                # a lock is worth waiting for, anything else retrying is not
                message = str(e).lower()
                if "locked" not in message and "busy" not in message:
                    break
                time.sleep(delay)
                delay = min(delay * 2.0, 2.0)

        if not self._write_warned:
            self._write_warned = True
            print_acc(
                f"UILogger: could not {description} in {os.path.basename(self.log_file)} "
                f"({last_error}). Continuing; anything buffered will be retried."
            )
        return False

    # collect the log to send
    def log(self, log_dict):
        # log_dict is like {'learning_rate': learning_rate}
        if not isinstance(log_dict, dict):
            raise TypeError("log_dict must be a dict")
        self._log_to_commit.update(log_dict)

    # send the log
    def commit(self, step: Optional[int] = None):
        if not self._started:
            self.start()

        if not self._log_to_commit:
            return

        if step is None:
            step = self._step_counter
            self._step_counter += 1
        else:
            step = int(step)
            if step >= self._step_counter:
                self._step_counter = step + 1

        # On the first commit of this run, prune any rows from a prior run
        # whose step is greater than where we are resuming from. If it could not
        # be done yet (db locked) try again on the next commit; newly logged
        # steps are never affected by it.
        if not self._first_commit_done and self._prune_future_steps(step):
            self._first_commit_done = True

        wall_time = time.time()

        # buffer step row (upsert later)
        self._pending_steps.append((step, wall_time))

        # buffer metrics rows + key min/max updates
        for k, v in self._log_to_commit.items():
            k = k if isinstance(k, str) else str(k)
            vr, vt = self._coerce_value(v)

            self._pending_metrics.append((step, k, vr, vt))

            if k in self._pending_key_minmax:
                lo, hi = self._pending_key_minmax[k]
                if step < lo:
                    lo = step
                if step > hi:
                    hi = step
                self._pending_key_minmax[k] = (lo, hi)
            else:
                self._pending_key_minmax[k] = (step, step)

        self._log_to_commit = {}

        # flush conditions
        now = time.time()
        if (
            len(self._pending_metrics) >= self._flush_every_n
            or (now - self._last_flush) >= self._flush_every_secs
        ):
            self._flush()

        # let extensions mirror their own buffers at the same commit boundary
        train_hooks.emit('log_commit', self, step)

    # log image
    def log_image(self, *args, **kwargs):
        # this doesnt log images for now
        pass

    # finish logging
    def finish(self):
        # before tearing down, so extensions can flush their own tables through
        # this same connection while it is still open
        train_hooks.emit('log_finish', self)
        if not self._started:
            return

        self._flush()

        assert self._con is not None
        self._con.close()
        self._con = None
        self._started = False

    # -------------------------
    # internal
    # -------------------------

    def _init_schema(self) -> List[str]:
        return [
            """
            CREATE TABLE IF NOT EXISTS steps (
                step      INTEGER PRIMARY KEY,
                wall_time REAL NOT NULL
            );
            """,
            """
            CREATE TABLE IF NOT EXISTS metric_keys (
                key             TEXT PRIMARY KEY,
                first_seen_step INTEGER,
                last_seen_step  INTEGER
            );
            """,
            """
            CREATE TABLE IF NOT EXISTS metrics (
                step       INTEGER NOT NULL,
                key        TEXT NOT NULL,
                value_real REAL,
                value_text TEXT,
                PRIMARY KEY (step, key),
                FOREIGN KEY (step) REFERENCES steps(step) ON DELETE CASCADE
            );
            """,
            "CREATE INDEX IF NOT EXISTS idx_metrics_key_step ON metrics (key, step);",
        ]

    def _coerce_value(self, v: Any) -> Tuple[Optional[float], Optional[str]]:
        if v is None:
            return None, None
        if isinstance(v, bool):
            return float(int(v)), None
        if isinstance(v, (int, float)):
            return float(v), None
        try:
            return float(v), None  # type: ignore[arg-type]
        except Exception:
            return None, str(v)

    def _prune_future_steps(self, current_step: int) -> bool:
        con = self._con
        if con is None:
            return False

        statements = [
            ("DELETE FROM steps WHERE step > ?;", (current_step,)),
            # metrics rows cascade via FK ON DELETE CASCADE
            # drop any keys that no longer have any metrics, and clamp last_seen_step
            (
                "DELETE FROM metric_keys "
                "WHERE NOT EXISTS (SELECT 1 FROM metrics WHERE metrics.key = metric_keys.key);",
            ),
            (
                "UPDATE metric_keys "
                "SET last_seen_step = (SELECT MAX(step) FROM metrics WHERE metrics.key = metric_keys.key) "
                "WHERE last_seen_step > ?;",
                (current_step,),
            ),
        ]

        # same thing for the step-keyed tables other features own, if they exist
        existing = {
            row[0]
            for row in con.execute("SELECT name FROM sqlite_master WHERE type='table';")
        }
        statements += [
            (f'DELETE FROM "{table}" WHERE step > ?;', (current_step,))
            for table in self._step_tables
            if table in existing
        ]

        return self.write(statements, "prune steps after the resume point")

    def _flush(self) -> None:
        if not self._pending_steps and not self._pending_metrics:
            return

        statements = []

        # steps upsert
        if self._pending_steps:
            statements.append((
                "INSERT INTO steps(step, wall_time) VALUES(?, ?) "
                "ON CONFLICT(step) DO UPDATE SET wall_time=excluded.wall_time;",
                list(self._pending_steps),
            ))

        # keys table upsert (maintains list of keys + seen range)
        if self._pending_key_minmax:
            statements.append((
                "INSERT INTO metric_keys(key, first_seen_step, last_seen_step) VALUES(?, ?, ?) "
                "ON CONFLICT(key) DO UPDATE SET "
                "first_seen_step=MIN(metric_keys.first_seen_step, excluded.first_seen_step), "
                "last_seen_step=MAX(metric_keys.last_seen_step, excluded.last_seen_step);",
                [(k, lo, hi) for k, (lo, hi) in self._pending_key_minmax.items()],
            ))

        # metrics upsert
        if self._pending_metrics:
            statements.append((
                "INSERT INTO metrics(step, key, value_real, value_text) VALUES(?, ?, ?, ?) "
                "ON CONFLICT(step, key) DO UPDATE SET "
                "value_real=excluded.value_real, value_text=excluded.value_text;",
                list(self._pending_metrics),
            ))

        # on failure the buffers stay filled so the next flush resends them
        if not self.write(statements, "write buffered log rows"):
            return

        self._pending_steps.clear()
        self._pending_metrics.clear()
        self._pending_key_minmax.clear()
        self._last_flush = time.time()


# create logger based on the logging config
def create_logger(
    logging_config: LoggingConfig,
    all_config: OrderedDict,
    save_root: Optional[str] = None,
):
    if logging_config.use_wandb:
        project_name = logging_config.project_name
        run_name = logging_config.run_name
        return WandbLogger(project=project_name, run_name=run_name, config=all_config)
    elif logging_config.use_ui_logger:
        if save_root is None:
            raise ValueError("save_root must be provided when using UILogger")
        log_file = os.path.join(save_root, "loss_log.db")
        return UILogger(log_file=log_file)
    else:
        return EmptyLogger()
