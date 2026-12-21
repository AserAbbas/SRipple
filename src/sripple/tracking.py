# SPDX-License-Identifier: GPL-3.0-or-later
"""Frequency continuation of damped P-SV modes, separate from elastic rank."""

from dataclasses import asdict, dataclass, replace

import numpy as np
from scipy.optimize import linear_sum_assignment

from .continuum import ContinuumError, mode_shape, solve_continuum_modes
from .control import checkpoint, controlled
from .tlm import MeshLimitError, ModalResult, compute_modes
from .version import __version__


@dataclass(frozen=True)
class TrackingOptions:
    """Controls for matching and adaptive frequency sampling.

    Parameters
    ----------
    min_mac : float, default .75
        Minimum squared normalized displacement overlap.
    max_step : float, default .15
        Largest relative complex wavenumber prediction error.
    min_margin : float, default .04
        Minimum cost advantage over either endpoint's next feasible match.
    max_depth : int, default 4
        Bisections per input interval along any one path. Zero disables them.
    max_extra : int, default 64
        Total number of extra frequency solves, including unsuccessful rows.
    min_step_hz : float, default .005
        Smallest permitted spacing introduced by bisection, in Hz.
    refine_count_changes : bool, default True
        Refine changes in the number of elastic seeds to the same limits as
        rank exchanges. False restores the earlier single split for a clear
        count change with no other indication of a difficult link.
    samples_per_layer : int, default 32
        Minimum number of quadrature points in each finite solid layer.
    """

    min_mac: float = 0.75
    max_step: float = 0.15
    min_margin: float = 0.04
    max_depth: int = 4
    max_extra: int = 64
    min_step_hz: float = 0.005
    samples_per_layer: int = 32
    refine_count_changes: bool = True

    def __post_init__(self):
        if not isinstance(self.refine_count_changes, bool):
            raise ValueError("refine_count_changes must be True or False")
        for key in ("min_mac", "max_step", "min_margin", "min_step_hz"):
            v = getattr(self, key)
            if (
                isinstance(v, (bool, np.bool_))
                or not isinstance(v, (int, float, np.integer, np.floating))
                or not np.isfinite(v)
                or v <= 0
                or (key == "min_mac" and v > 1)
            ):
                raise ValueError("Invalid " + key)
        for key, low in [("max_depth", 0), ("max_extra", 0), ("samples_per_layer", 4)]:
            v = getattr(self, key)
            if isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer)) or v < low:
                raise ValueError("Invalid " + key)


def _grid(profile, frequencies, options):
    # Midpoint quadrature. Extend into the halfspace on a graded common grid.
    z, weights = [], []
    top = 0.0
    for layer in profile.layers:
        n = max(
            options.samples_per_layer,
            int(np.ceil(12 * layer.thickness * frequencies[-1] / layer.vs)),
        )
        dz = layer.thickness / n
        z.extend(top + (np.arange(n) + 0.5) * dz)
        weights.extend(np.full(n, layer.density * dz))
        top += layer.thickness
    hs = profile.halfspace
    end = 4 * hs.vs / frequencies[0]
    start = hs.vs / (128 * frequencies[-1])
    edges = np.r_[0.0, np.geomspace(start, end, max(128, 4 * options.samples_per_layer))]
    z.extend(top + 0.5 * (edges[1:] + edges[:-1]))
    weights.extend(hs.density * np.diff(edges))
    return np.array(z), np.sqrt(np.tile(weights, 2))


@dataclass
class _Row:
    f: float
    slots: np.ndarray
    ranks: np.ndarray
    k: np.ndarray
    shapes: np.ndarray
    status: np.ndarray
    requested: bool
    checked: bool
    complete: bool = True


def _row(result, i, k, grid, damping, requested):
    z, weight = grid
    f = float(result.frequency[i])
    checkpoint("branch_shapes", frequency=f, requested=requested)
    sel = np.isfinite(k) & np.isfinite(result.elastic_rank[i]) & result.tracking_ok[i]
    slots = np.flatnonzero(sel)
    slots = slots[np.argsort(result.elastic_rank[i, slots])]
    k = k[slots]
    ranks = result.elastic_rank[i, slots].astype(int)
    shapes = np.zeros((len(k), len(weight)), complex)
    status = np.full(len(k), "unverified mesh", dtype="U120")
    accuracy = (result.diagnostics or {}).get("accuracy")
    checked = accuracy is not None and bool(accuracy["frequency_converged"][i])
    if len(k) and (accuracy is None or checked):
        roots = solve_continuum_modes(result.profile, [f], k, damping=damping, strict=False)
        for j in range(len(k)):
            if not roots.accepted[0, j]:
                status[j] = str(roots.messages[0, j])
                continue
            try:
                shape = mode_shape(roots, 0, j, depths=z)
            except ContinuumError as exc:
                status[j] = str(exc)
                continue
            vec = weight * np.r_[shape.ux, shape.uz]
            norm = np.linalg.norm(vec)
            if np.isfinite(norm) and norm > 0:
                shapes[j] = vec / norm
                status[j] = "ok"
            else:
                status[j] = "invalid shape"
    # A failed continuation, rejected shape or failed mesh check must never
    # be interpreted as a transition in the number of elastic seeds.
    diag = result.diagnostics or {}
    complete = bool(
        (accuracy is None or checked)
        and np.all(status == "ok")
        and "n_elastic" in diag
        and diag["n_elastic"][i] == len(slots)
        and ("n_failed" not in diag or not diag["n_failed"][i])
    )
    return _Row(f, slots, ranks, k, shapes, status, requested, checked, complete)


def _match(a, b, opt):
    """Symmetric complex-k predictor, MAC and conservative one-to-one gates."""
    na, nb = len(a.k), len(b.k)
    reasons = set()
    if na != nb:
        reasons.add("count")
    if not na or not nb:
        return {}, reasons
    # k_pred(b) = k(a) * f_b / f_a. Normalize symmetrically for reversibility.
    pred = a.k[:, None] * (b.f / a.f)
    step = 2 * abs(pred - b.k) / (abs(pred) + abs(b.k))
    mac = np.clip(abs(a.shapes.conj() @ b.shapes.T) ** 2, 0.0, 1.0)
    valid = (step <= opt.max_step) & (mac >= opt.min_mac)
    cost = np.where(valid, step / opt.max_step + 1 - mac, np.inf)
    # Each left endpoint has a dummy option. Invalid pairs cannot steal a match.
    rows, cols = linear_sum_assignment(np.c_[cost, np.full((na, na), 2.0)])
    links = {}
    for i, j in zip(rows, cols):
        if j >= nb:
            continue
        alt = min(
            np.delete(cost[i], j).min(initial=np.inf), np.delete(cost[:, j], i).min(initial=np.inf)
        )
        margin = alt - cost[i, j]
        if margin < opt.min_margin:
            reasons.add("ambiguous")
            continue
        links[j] = (i, mac[i, j], step[i, j], margin)
        if a.ranks[i] != b.ranks[j]:
            reasons.add("rank")
        if mac[i, j] < (1 + opt.min_mac) / 2 or step[i, j] > opt.max_step / 2:
            reasons.add("rapid")
    if len(links) < min(na, nb):
        reasons.add("unresolved")
    # An exchange of damped phase speeds need not coincide with an
    # elastic-rank exchange. Resolve the two events separately.
    if len(links) > 1:
        paired = sorted(links, key=lambda j: a.k[links[j][0]].real)
        if np.any(np.diff([b.k[j].real for j in paired]) < 0):
            reasons.add("speed_order")
    return links, reasons


def _midpoint(result, f, count_change, details):
    s = result.run_metadata["settings"]
    solver = s.get("damped_solver", "dense")
    if "accuracy" in s:
        from .adaptive import AccuracyOptions, compute_modes_auto

        return compute_modes_auto(
            result.profile,
            [f],
            accuracy=AccuracyOptions(**s["accuracy"]),
            mesh=s["requested_mesh"],
            damping=s["damping"],
            damped_solver=solver,
            amplitudes=s["amplitudes"],
            source_direction=result.source_direction,
            strict=False,
        )
    design = result.diagnostics["mesh_design_frequency_hz"]
    mesh = replace(s["mesh"], design_frequency_hz=design)
    # The half-space discretization is particularly sensitive to the spacing
    # of its deeper elements near a new elastic seed. Reduce their growth
    # while retaining the original depth, search limits and first length.
    if count_change and mesh.pml_growth > 1.25 and result.profile.max_damping(s["damping"]) > 0:
        from .adaptive import _variants

        mesh = _variants(mesh, False)["halfspace_growth"]
        details.update(local_pml_growth=mesh.pml_growth, local_n_pml=mesh.n_pml)
    kwargs = {
        key: s[key]
        for key in (
            "damping",
            "vmin_factor",
            "vmax",
            "continuation_min_step",
            "continuation_max_solves",
        )
    }
    return compute_modes(
        result.profile,
        [f],
        mesh=mesh,
        amplitudes=False,
        damped_solver=solver,
        source_direction=result.source_direction,
        strict=False,
        warn_weak_decay=False,
        **kwargs,
    )


def _failed_new_seed(left, trial, right, direct, opt):
    """Reject only an optional extra seed with no validated displacement."""
    bad = np.flatnonzero(trial.status != "ok")
    n = len(left.k)
    if (
        trial.requested
        or not left.complete
        or not right.complete
        or len(bad) != 1
        or len(right.k) != n + 1
        or len(trial.k) != n + 1
        or len(direct) != n
    ):
        return None
    first, _ = _match(left, trial, opt)
    second, _ = _match(trial, right, opt)
    i = int(bad[0])
    if (
        i in first
        or len(first) != n
        or set(second) != set(direct)
        or any(
            second[j][0] not in first or first[second[j][0]][0] != link[0]
            for j, link in direct.items()
        )
    ):
        return None
    return {
        "frequency": trial.f,
        "elastic_rank": int(trial.ranks[i]),
        "message": str(trial.status[i]),
        "real_k": float(trial.k[i].real),
        "attenuation_np_m": float(trial.k[i].imag),
    }


def _refine(result, rows, grid, opt, damping):
    # Breadth-first so a difficult low-frequency interval cannot use all levels first.
    from collections import deque

    freqs = sorted(rows)
    queue = deque((a, b, 0) for a, b in zip(freqs, freqs[1:]))
    history, final = [], {}
    extra = 0
    while queue:
        checkpoint()
        a, b, depth = queue.popleft()
        links, reasons = _match(rows[a], rows[b], opt)
        mid = a + (b - a) / 2
        if not reasons:
            final[b] = links
            continue
        details = {}
        if (
            not opt.refine_count_changes
            and depth
            and reasons == {"count"}
            and abs(len(rows[a].k) - len(rows[b].k)) == 1
        ):
            # A single new root with unambiguous surviving modes needs no cutoff search.
            action = "count_only"
        elif depth >= opt.max_depth:
            action = "depth_limit"
        elif min(mid - a, b - mid) < opt.min_step_hz:
            action = "spacing_limit"
        elif extra >= opt.max_extra:
            action = "budget_limit"
        else:
            action = "bisect"
            extra += 1
            try:
                r = _midpoint(result, mid, "count" in reasons, details)
            except MeshLimitError as exc:
                if "local_n_pml" not in details:
                    raise
                # Respect the user's memory ceiling and retain the wider interval.
                history.append(
                    dict(
                        left=a,
                        right=b,
                        depth=depth,
                        reasons=sorted(reasons),
                        action="mesh_limit",
                        message=str(exc),
                        **details,
                    )
                )
                final[b] = links
                continue
            trial = _row(r, 0, r.complex_wavenumber[0], grid, damping, False)
            rejection = _failed_new_seed(rows[a], trial, rows[b], links, opt)
            if rejection is not None:
                # Retain the wider bracket. All previously established modes
                # must match directly AND via the midpoint. Do not manufacture
                # an isolated branch ID for a failed additional seed.
                action = "new_seed_rejected"
                details.update(rejection)
            else:
                rows[mid] = trial
                queue.extend(((a, mid, depth + 1), (mid, b, depth + 1)))
        history.append(
            dict(left=a, right=b, depth=depth, reasons=sorted(reasons), action=action, **details)
        )
        if action != "bisect":
            final[b] = links
    return history, final


def _assemble(result, rows, history, final, opt, inverse):
    # Sparse samples keep storage linear even when a mode repeatedly loses identity.
    ids = np.full(result.velocity.shape, -1, dtype=np.int64)
    samples = []
    starts = []
    previous = {}
    left = None
    count = 0
    for f in sorted(rows):
        row = rows[f]
        current = {}
        for j, rank in enumerate(row.ranks):
            if j in final.get(f, {}):
                i, mac, step, margin = final[f][j]
                branch = previous[i]
            else:
                branch = count
                count += 1
                mac = step = margin = np.nan
            current[j] = branch
            samples.append(
                (
                    f,
                    branch,
                    rank,
                    row.k[j],
                    row.requested,
                    row.checked,
                    row.status[j],
                    mac,
                    step,
                    margin,
                )
            )
            if row.requested:
                ids[inverse[f], row.slots[j]] = branch
        # Record the sampled bracket, never an extrapolated endpoint.
        # Only a clean increase with every prior branch retained qualifies.
        if (
            left is not None
            and left.complete
            and row.complete
            and len(current) == len(previous) + 1
            and len(final.get(f, {})) == len(previous)
        ):
            new = next(j for j in current if j not in final.get(f, {}))
            starts.append(
                {
                    "branch_id": current[new],
                    "lower_hz": left.f,
                    "upper_hz": f,
                    "elastic_rank": int(row.ranks[new]),
                    "velocity_m_s": float(2 * np.pi * f / row.k[new].real),
                    "attenuation_np_m": float(row.k[new].imag),
                    "mesh_checked": bool(left.checked and row.checked),
                }
            )
        previous = current
        left = row
    keys = (
        "frequency",
        "branch_id",
        "elastic_rank",
        "k",
        "requested",
        "mesh_checked",
        "shape_status",
        "mac",
        "relative_step",
        "margin",
    )
    types = (float, int, int, complex, bool, bool, "U120", float, float, float)
    table = {
        key: np.asarray([v[i] for v in samples], dtype=dtype)
        for i, (key, dtype) in enumerate(zip(keys, types))
    }
    return {
        "version": __version__,
        "options": asdict(opt),
        "branch_id": ids,
        "samples": table,
        "branch_count": count,
        "refinement": history,
        "seed_starts": starts,
        "extra_frequencies": np.array(sorted(f for f in rows if not rows[f].requested), float),
    }


@controlled
def track_branches(result, *, options=None, control=None):
    """Associate P-SV modes across frequency without changing any solver columns.

    Parameters
    ----------
    result : ModalResult
        Output from compute_modes or compute_modes_auto with original settings.
    options : TrackingOptions or None, optional
        Default: None. Use default matching thresholds and bisection limits.
    control : RunControl or None, optional
        Default: None. Cooperative cancellation, progress and time limit.

    Returns
    -------
    ModalResult
        A shallow copy with diagnostics['branch_tracking']. Its branch_id array
        aligns with the input slots (-1 for missing). The sparse samples table
        includes inserted frequencies. A new ID starts after any rejected link.
        These labels describe this particular run, not a global mode number.
        seed_starts brackets clean increases of one in the resolved elastic
        mode count. Each upper endpoint is an actual damped calculation if
        loss is present. These brackets do not locate damped cutoffs.
    """
    if not isinstance(result, ModalResult):
        raise TypeError("result must be a P-SV ModalResult")
    opt = TrackingOptions() if options is None else options
    if not isinstance(opt, TrackingOptions):
        raise TypeError("options must be TrackingOptions")
    if result.run_metadata.get("operation") not in ("compute_modes", "compute_modes_auto") or any(
        x is None for x in (result.elastic_rank, result.attenuation, result.tracking_ok)
    ):
        raise ValueError("Tracking needs original solver arrays and run settings")
    damping = result.run_metadata["settings"]["damping"]
    groups = {}
    for i, f in enumerate(result.frequency):
        groups.setdefault(float(f), []).append(i)
    grid = _grid(result.profile, sorted(groups), opt)
    k = result.complex_wavenumber
    rows = {
        f: _row(result, indices[0], k[indices[0]], grid, damping, True)
        for f, indices in sorted(groups.items())
    }
    history, final = _refine(result, rows, grid, opt, damping)
    diag = _assemble(result, rows, history, final, opt, groups)
    return replace(result, diagnostics={**result.diagnostics, "branch_tracking": diag})


def branch_curves(result):
    """Iterate over continuous segments, including any intermediate solves.

    Parameters
    ----------
    result : ModalResult
        Output of track_branches.

    Returns
    -------
    iterator
        Tuples of (branch ID, frequencies in Hz, speed in m/s, attenuation in
        Np/m, local elastic ranks). A one-point segment is an isolated root.
    """
    table = result.diagnostics["branch_tracking"]["samples"]
    order = np.argsort(table["branch_id"], kind="stable")
    for idx in np.split(order, np.flatnonzero(np.diff(table["branch_id"][order])) + 1):
        if len(idx):
            f, k = table["frequency"][idx], table["k"][idx]
            yield (
                int(table["branch_id"][idx[0]]),
                f,
                2 * np.pi * f / k.real,
                k.imag,
                table["elastic_rank"][idx],
            )
