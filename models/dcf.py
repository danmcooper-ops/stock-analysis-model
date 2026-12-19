# models/dcf.py
import math
import warnings as _py_warnings

import numpy as np

from models.montecarlo import (
    DEFAULT_SEED,
    correlate, fv_quantiles, lognormal_from_uniform, normal_from_uniform,
    sobol_indices, sobol_uniforms, split_lognormal_from_uniform, truncated_normal_from_uniform,
    growth_sigma as _default_growth_sigma,
)
from models.valuation_types import Valuation, _validate_count, _validate_numeric

# Monte Carlo constraint walls. MC_MIN_SPREAD mirrors two_stage_ev's default
# min_spread so a clipped draw is valued exactly the way the point estimate
# values a too-tight spread; MC_WACC_FLOOR is a plausibility bound on the
# discount rate (the point estimate has no such floor).
MC_WACC_FLOOR = 0.03
MC_MIN_SPREAD = 0.025

# The simulation's uncertain inputs, in Sobol-dimension order. The terminal
# growth draw shares its correlated part with the discount rate, so in the
# attribution "discount_rate" includes that shared component and
# "terminal_growth" is terminal growth's own, independent part.
MC_DCF_DRIVERS = ('growth', 'discount_rate', 'terminal_growth', 'exit_multiple')
# Seed offset for the attribution's own Sobol sequence, so the main draws
# (and every published percentile) are unchanged by turning it on.
_ATTRIBUTION_SEED_XOR = 0x9E3779B9


def _dcf_validate_core(base_fcf, growth_rate, discount_rate, terminal_growth):
    """Shared input validation for DCF entry points.

    Returns clean floats or raises ValueError. Bounds chosen wide enough
    to accept any sensible input but reject obvious garbage (NaN, inf,
    growth = 200%, negative discount rate).
    """
    base_fcf = _validate_numeric('base_fcf', base_fcf, positive=True)
    growth_rate = _validate_numeric('growth_rate', growth_rate, low=-0.5, high=1.0)
    discount_rate = _validate_numeric('discount_rate', discount_rate,
                                      positive=True, low=0.01, high=0.50)
    terminal_growth = _validate_numeric('terminal_growth', terminal_growth,
                                        low=-0.10, high=0.10)
    return base_fcf, growth_rate, discount_rate, terminal_growth


def _validate_years(total_years, stage1_years):
    """Reject year parameters that would corrupt the projection loops.

    Non-integer or non-positive years break the vectorized Monte Carlo
    array shapes; stage1 > total silently disables the fade stage.
    """
    for name, v in (('total_years', total_years), ('stage1_years', stage1_years)):
        if isinstance(v, bool) or not isinstance(v, (int, np.integer)):
            raise ValueError(f"{name} must be an integer, got {v!r}")
    if total_years < 1:
        raise ValueError(f"total_years must be >= 1, got {total_years}")
    if not (0 <= stage1_years <= total_years):
        raise ValueError(
            f"stage1_years must be in [0, total_years], got "
            f"stage1_years={stage1_years}, total_years={total_years}")


def _confidence_from_warnings(warns):
    """Heuristic confidence for a Valuation: 1.0 minus 0.15 per soft
    warning, floored at 0.4. Invalid inputs use Valuation.invalid (0.0)."""
    return max(0.4, 1.0 - 0.15 * len(warns))


def _stage1_offsets(stage1_offsets, stage1_years):
    """Validated per-year stage-1 growth offsets, or None.

    With offsets, year k of stage 1 grows at growth_rate + offsets[k-1] (a
    path that holds near-term growth and fades toward growth_rate, the
    long-run stage-1 rate); stage 2 still fades from growth_rate to terminal
    growth. None keeps the constant stage-1 rate.
    """
    if stage1_offsets is None:
        return None
    off = tuple(float(x) for x in stage1_offsets)
    if len(off) != stage1_years or not all(math.isfinite(x) for x in off):
        raise ValueError(f'stage1_offsets must be {stage1_years} finite numbers')
    return off


def _growth_at(yr, growth_rate, effective_tg, total_years, stage1_years, offsets):
    if yr <= stage1_years:
        return growth_rate + (offsets[yr - 1] if offsets else 0.0)
    fade = (yr - stage1_years) / (total_years - stage1_years)
    return growth_rate + (effective_tg - growth_rate) * fade


def two_stage_ev_valuation(base_fcf, growth_rate, discount_rate, terminal_growth,
                           total_years=10, stage1_years=5, min_spread=0.025,
                           stage1_offsets=None):
    """
    Two-stage DCF enterprise value, returned as a Valuation envelope.
    Stage 1 (years 1–stage1_years): constant `growth_rate`, or
    growth_rate + stage1_offsets[k] when a per-year path is given.
    Stage 2 (years stage1_years+1–total_years): linear fade to `terminal_growth`.
    Gordon Growth terminal value applied after final year.

    value is None on invalid inputs or when discount_rate <= terminal_growth,
    with the reason in `warnings`. Soft issues (initial growth > 25%, negative
    growth, terminal-value share > 80% of EV) are still emitted as Python
    warnings AND recorded on the envelope so downstream consumers see them
    without scraping logs.
    """
    method = 'two_stage_ev_ggm'
    warns = []

    def _warn(msg):
        warns.append(msg)
        _py_warnings.warn(msg, RuntimeWarning, stacklevel=3)

    try:
        base_fcf, growth_rate, discount_rate, terminal_growth = _dcf_validate_core(
            base_fcf, growth_rate, discount_rate, terminal_growth)
        _validate_years(total_years, stage1_years)
        offsets = _stage1_offsets(stage1_offsets, stage1_years)
    except ValueError as e:
        _py_warnings.warn(f"two_stage_ev input invalid: {e}", RuntimeWarning, stacklevel=3)
        return Valuation.invalid(method, f'input invalid: {e}')

    inputs = {'base_fcf': base_fcf, 'growth_rate': growth_rate,
              'discount_rate': discount_rate, 'terminal_growth': terminal_growth,
              'total_years': total_years, 'stage1_years': stage1_years}
    if offsets:
        inputs['stage1_offsets'] = offsets

    if discount_rate <= terminal_growth:
        return Valuation.invalid(
            method, 'discount_rate <= terminal_growth — Gordon terminal value undefined',
            inputs)

    effective_tg = terminal_growth
    if discount_rate - terminal_growth < min_spread:
        effective_tg = discount_rate - min_spread
        inputs['effective_terminal_growth'] = effective_tg

    first_g = growth_rate + (offsets[0] if offsets else 0.0)
    if first_g > 0.25:
        _warn(f'Initial growth {first_g:.1%} is aggressive — sustained >25% is rare')
    if first_g < 0:
        _warn(f'Negative growth ({first_g:.1%}) — verify this reflects secular decline, '
              'not a transient dip')

    projected = []
    prev = base_fcf
    for yr in range(1, total_years + 1):
        g = _growth_at(yr, growth_rate, effective_tg, total_years, stage1_years, offsets)
        prev = prev * (1 + g)
        projected.append(prev)

    pv_fcfs = sum(fcf / (1 + discount_rate) ** t
                  for t, fcf in enumerate(projected, 1))
    terminal_fcf = projected[-1] * (1 + effective_tg)
    terminal_value = terminal_fcf / (discount_rate - effective_tg)
    pv_terminal = terminal_value / (1 + discount_rate) ** total_years
    ev = pv_fcfs + pv_terminal

    tv_share = pv_terminal / ev if ev > 0 else 1.0
    if tv_share > 0.80:
        _warn(f'Terminal value is {tv_share:.0%} of EV — result rests almost entirely '
              'on terminal assumptions')

    return Valuation(value=ev, method=method,
                     confidence=_confidence_from_warnings(warns),
                     warnings=tuple(warns), inputs_used=inputs)


def two_stage_ev(base_fcf, growth_rate, discount_rate, terminal_growth,
                 total_years=10, stage1_years=5, min_spread=0.025,
                 stage1_offsets=None):
    """Legacy float|None wrapper around two_stage_ev_valuation()."""
    return two_stage_ev_valuation(
        base_fcf, growth_rate, discount_rate, terminal_growth,
        stage1_offsets=stage1_offsets,
        total_years=total_years, stage1_years=stage1_years,
        min_spread=min_spread).value


def fair_value_per_share(enterprise_value, net_debt, shares_outstanding):
    """Equity value per share = (EV - Net Debt) / Shares."""
    if enterprise_value is None or shares_outstanding is None or shares_outstanding <= 0:
        return None
    equity_value = enterprise_value - (net_debt or 0)
    if equity_value <= 0:
        return None
    return equity_value / shares_outstanding


def fair_value_leg(enterprise_value, net_debt, shares_outstanding):
    """One terminal-value method's value per share for blend_fair_value_legs:
    0.0 when the method ran and debt exceeds its value, None only when it could
    not run. fair_value_per_share gives None for both, and the blend then
    dropped the bad news and reported the other leg alone."""
    if enterprise_value is None or shares_outstanding is None or shares_outstanding <= 0:
        return None
    return fair_value_per_share(enterprise_value, net_debt, shares_outstanding) or 0.0


def two_stage_ev_exit_multiple_valuation(base_fcf, growth_rate, discount_rate,
                                         terminal_growth, base_ebitda, exit_multiple,
                                         total_years=10, stage1_years=5,
                                         min_spread=0.025, stage1_offsets=None):
    """Two-stage DCF with EV/EBITDA exit multiple, as a Valuation envelope.

    FCF projection identical to two_stage_ev().
    Terminal Value = Year 10 EBITDA × exit_multiple (instead of Gordon Growth).
    value is None on invalid inputs, with the reason in `warnings`.
    """
    method = 'two_stage_ev_exit_multiple'
    warns = []

    def _warn(msg):
        warns.append(msg)
        _py_warnings.warn(msg, RuntimeWarning, stacklevel=3)

    try:
        base_fcf, growth_rate, discount_rate, terminal_growth = _dcf_validate_core(
            base_fcf, growth_rate, discount_rate, terminal_growth)
        base_ebitda = _validate_numeric('base_ebitda', base_ebitda, positive=True)
        exit_multiple = _validate_numeric('exit_multiple', exit_multiple,
                                          positive=True, low=3.0, high=40.0)
        _validate_years(total_years, stage1_years)
        offsets = _stage1_offsets(stage1_offsets, stage1_years)
    except ValueError as e:
        _py_warnings.warn(f"two_stage_ev_exit_multiple input invalid: {e}", RuntimeWarning, stacklevel=3)
        return Valuation.invalid(method, f'input invalid: {e}')

    inputs = {'base_fcf': base_fcf, 'growth_rate': growth_rate,
              'discount_rate': discount_rate, 'terminal_growth': terminal_growth,
              'base_ebitda': base_ebitda, 'exit_multiple': exit_multiple,
              'total_years': total_years, 'stage1_years': stage1_years}

    if discount_rate <= terminal_growth:
        return Valuation.invalid(
            method, 'discount_rate <= terminal_growth — fade target undefined', inputs)

    effective_tg = terminal_growth
    if discount_rate - terminal_growth < min_spread:
        effective_tg = discount_rate - min_spread

    # Project FCFs (same as GGM version)
    projected_fcf = []
    prev_fcf = base_fcf
    for yr in range(1, total_years + 1):
        g = _growth_at(yr, growth_rate, effective_tg, total_years, stage1_years, offsets)
        prev_fcf = prev_fcf * (1 + g)
        projected_fcf.append(prev_fcf)

    pv_fcfs = sum(fcf / (1 + discount_rate) ** t
                  for t, fcf in enumerate(projected_fcf, 1))

    # Project EBITDA forward with same growth pattern
    prev_ebitda = base_ebitda
    for yr in range(1, total_years + 1):
        g = _growth_at(yr, growth_rate, effective_tg, total_years, stage1_years, offsets)
        prev_ebitda = prev_ebitda * (1 + g)

    terminal_value = prev_ebitda * exit_multiple
    pv_terminal = terminal_value / (1 + discount_rate) ** total_years
    ev = pv_fcfs + pv_terminal

    tv_share = pv_terminal / ev if ev > 0 else 1.0
    if tv_share > 0.80:
        _warn(f'Terminal value is {tv_share:.0%} of EV — exit-multiple assumption drives result')

    return Valuation(value=ev, method=method,
                     confidence=_confidence_from_warnings(warns),
                     warnings=tuple(warns), inputs_used=inputs)


def blend_fair_value_legs(fv_ggm, fv_exit):
    """Combine the GGM and exit-multiple per-share legs into the headline
    fair value: the average when both ran, otherwise the one that did. A leg
    worth nothing after debt counts as 0 (fair_value_leg); a blend of nothing
    is no fair value (None). Shared by run_forward_dcf and reverse_dcf so the
    reverse solve targets the SAME number the forward model reports, and
    _mc_dcf_eval blends each draw the same way.
    """
    legs = [v for v in (fv_ggm, fv_exit) if v is not None]
    return (sum(legs) / len(legs) or None) if legs else None


def two_stage_ev_exit_multiple(base_fcf, growth_rate, discount_rate,
                               terminal_growth, base_ebitda, exit_multiple,
                               total_years=10, stage1_years=5, min_spread=0.025,
                               stage1_offsets=None):
    """Legacy float|None wrapper around two_stage_ev_exit_multiple_valuation()."""
    return two_stage_ev_exit_multiple_valuation(
        base_fcf, growth_rate, discount_rate, terminal_growth,
        base_ebitda, exit_multiple, total_years=total_years,
        stage1_years=stage1_years, min_spread=min_spread,
        stage1_offsets=stage1_offsets).value


def _mc_dcf_eval(u, *, base_fcf, growth_rate, discount_rate, terminal_growth,
                 net_debt, shares_outstanding, has_exit, base_ebitda, exit_multiple,
                 g_sigma, w_sigma, t_sigma, e_sigma, exit_mult_floor,
                 total_years, stage1_years, wacc_tg_corr,
                 stage1_offsets=None, base_sigma=None, base_sigma_low=None):
    """Fair value per share for each row of uniforms `u` (n x 4: growth,
    discount rate, terminal growth's own part, exit multiple; a fifth column,
    the base FCF level, when `base_sigma` is set).

    stage1_offsets shifts each stage-1 year around the drawn long-run rate
    (the growth draw moves the whole path). base_sigma draws the starting
    FCF log-normally around base_fcf (median-preserving, log-sd base_sigma),
    a level that persists through the projection; EBITDA keeps its own base,
    since the base-year noise is FCF's (cash conversion), not EBITDA's.
    base_sigma_low, when set, is the log-sd on the side that lowers the cash
    (base_sigma then governs the side that raises it): outcomes fall short
    further than they overshoot, mostly through failures.

    The scenario model behind monte_carlo_dcf, shared by its main run and its
    attribution so both value scenarios identically. Returns (fair values,
    wacc_floor_rate, number of terminal-growth draws clipped to the minimum
    spread, number of exit multiples floored).
    """
    n = u.shape[0]
    g_samples = normal_from_uniform(u[:, 0], growth_rate, g_sigma)

    # Discount rate: exact truncated normal at the plausibility floor. The
    # excluded mass is real signal of how hard the model is being forced.
    w_samples, wacc_floor_rate = truncated_normal_from_uniform(
        u[:, 1], discount_rate, w_sigma, lower=MC_WACC_FLOOR)

    # Terminal growth: correlated with the discount rate, then clipped to the
    # 2.5% minimum spread to MATCH the point estimate's min_spread
    # (two_stage_ev). A looser wall let clipped draws compute terminal values
    # on a tighter spread than the point estimate ever uses, biasing the MC
    # median/p90 above the point FV in exactly the clip-heavy cases.
    z_w = (w_samples - discount_rate) / w_sigma
    z_tg = correlate(z_w, normal_from_uniform(u[:, 2], 0.0, 1.0), wacc_tg_corr)
    tg_samples = terminal_growth + t_sigma * z_tg
    tg_wall = w_samples - MC_MIN_SPREAD
    n_tg_clipped = int(np.sum(tg_samples > tg_wall))
    tg_samples = np.minimum(tg_samples, tg_wall)

    # --- Vectorized FCF projection: shape (n, total_years) ---
    projected = np.empty((n, total_years))
    if base_sigma and base_sigma_low:
        base_draw = split_lognormal_from_uniform(u[:, 4], base_fcf, base_sigma_low, base_sigma)
    elif base_sigma:
        base_draw = lognormal_from_uniform(u[:, 4], base_fcf, base_sigma * base_fcf)
    else:
        base_draw = np.full(n, base_fcf)
    prev = base_draw.copy()
    growth_index = np.ones(n)          # cumulative growth, for terminal EBITDA
    for yr in range(total_years):
        yr1 = yr + 1  # 1-indexed
        if yr1 <= stage1_years:
            g = g_samples + (stage1_offsets[yr] if stage1_offsets else 0.0)
        else:
            fade = (yr1 - stage1_years) / (total_years - stage1_years)
            g = g_samples + (tg_samples - g_samples) * fade
        prev = prev * (1 + g)
        growth_index = growth_index * (1 + g)
        projected[:, yr] = prev

    # Discount factors: shape (n, total_years)
    years_arr = np.arange(1, total_years + 1)
    disc_factors = (1 + w_samples[:, np.newaxis]) ** years_arr[np.newaxis, :]
    pv_fcfs = np.sum(projected / disc_factors, axis=1)

    # --- GGM terminal value ---
    terminal_fcf = projected[:, -1] * (1 + tg_samples)
    spreads = w_samples - tg_samples
    tv_ggm = np.where(spreads > 0.005, terminal_fcf / spreads, 0)
    pv_tv_ggm = tv_ggm / (1 + w_samples) ** total_years
    ev_ggm = pv_fcfs + pv_tv_ggm

    equity_ggm = ev_ggm - net_debt
    fv_ggm = np.where(equity_ggm > 0, equity_ggm / shares_outstanding, 0)

    # --- Exit multiple terminal value (if available) ---
    n_em_floored = 0
    if not has_exit:
        return fv_ggm, wacc_floor_rate, n_tg_clipped, n_em_floored

    # Log-normal around the point multiple: never negative, right-skewed
    # like observed multiples. The floor stays as the pipeline's rule
    # (EXIT_MULT_MIN) and now only binds for genuinely low multiples.
    em_samples = lognormal_from_uniform(u[:, 3], exit_multiple, e_sigma)
    n_em_floored = int(np.sum(em_samples < exit_mult_floor))
    em_samples = np.maximum(em_samples, exit_mult_floor)

    # EBITDA follows the same growth path as FCF, so terminal EBITDA is
    # the base scaled by the FCF path's cumulative growth (not by the base
    # FCF draw: that noise is FCF's own).
    terminal_ebitda = base_ebitda * growth_index
    tv_exit = terminal_ebitda * em_samples
    pv_tv_exit = tv_exit / (1 + w_samples) ** total_years
    ev_exit = pv_fcfs + pv_tv_exit
    equity_exit = ev_exit - net_debt
    fv_exit = np.where(equity_exit > 0, equity_exit / shares_outstanding, 0)

    # --- Average methods ---
    # A method worth nothing after debt counts as 0, as in the point estimate
    # (blend_fair_value_legs). Taking the other one alone lifted a draw's value
    # exactly when things went badly.
    return (fv_ggm + fv_exit) / 2, wacc_floor_rate, n_tg_clipped, n_em_floored


def monte_carlo_dcf(base_fcf, growth_rate, discount_rate, terminal_growth,
                    net_debt, shares_outstanding,
                    base_ebitda=None, exit_multiple=None,
                    n_iterations=1000, growth_sigma=None,
                    wacc_sigma=0.01, tg_sigma=0.005,
                    exit_mult_sigma=None, exit_mult_floor=3.0,
                    total_years=10, stage1_years=5,
                    wacc_tg_corr=0.5, seed=None, attribution=False,
                    stage1_offsets=None, base_sigma=None, base_sigma_low=None):
    """Vectorized quasi-Monte Carlo simulation over DCF parameters.

    Scenarios come from a scrambled Sobol sequence (see models.montecarlo):
    growth_rate ~ normal; discount_rate ~ normal truncated at MC_WACC_FLOOR;
    terminal_growth ~ normal correlated with the discount rate at
    `wacc_tg_corr`, then clipped to discount_rate - MC_MIN_SPREAD (the same
    substitution two_stage_ev applies); exit_multiple ~ log-normal around the
    point multiple, floored at `exit_mult_floor`. For each scenario the fair
    value uses GGM + exit-multiple terminal values (averaged when both are
    available). `seed` selects the sequence — pass seed_from_ticker(ticker)
    so tickers get independent draws; None keeps the historical fixed seed.

    Returns dict with median_fv, mean_fv, p10_fv, p90_fv, std_fv, cv,
    n_valid, n_iterations, invalid_rate and the constraint diagnostics
    wacc_floor_rate (probability mass the discount-rate floor excluded),
    tg_wall_rate (share of draws clipped to the minimum spread),
    exit_floor_rate (share of exit multiples floored; None without the exit
    leg) and clip_rate = the largest of those, i.e. how hard the most
    binding wall was forcing the model. Also `quantiles`: the fair value at
    models.montecarlo.QUANTILE_LEVELS (1% to 99%), so a price can be placed
    in the distribution later, and `growth_sigma`, the sigma used. Returns
    None on invalid inputs or too few valid iterations.

    attribution=True adds `drivers` (each input's share of the spread: its
    total-effect Sobol index over the sum of them), `drivers_first` and
    `drivers_total` (the raw first-order and total-effect indices), keyed by
    MC_DCF_DRIVERS (exit_multiple only with the exit leg), or None when the
    fair value does not vary. It runs on its own Sobol sequence, so the
    main draws and every other field are the same with it on or off.

    The exit-multiple leg runs only when BOTH base_ebitda (> 0) and
    exit_multiple (> 0) are supplied; a non-finite or non-positive
    exit_multiple, or a non-finite base_ebitda, drops the leg with a
    RuntimeWarning rather than silently valuing it at the floor multiple.

    stage1_offsets (a per-year stage-1 path around growth_rate) and
    base_sigma (log-normal uncertainty of the starting FCF, a fifth Sobol
    dimension and the 'base_fcf' driver) are the growth-model v2 inputs;
    with both None the draws are exactly the four-dimension run.
    base_sigma_low (with base_sigma) widens the starting FCF's downside
    separately: log-sd base_sigma_low on the side that lowers it,
    base_sigma on the side that raises it, median unchanged.
    """
    try:
        base_fcf, growth_rate, discount_rate, terminal_growth = _dcf_validate_core(
            base_fcf, growth_rate, discount_rate, terminal_growth)
        shares_outstanding = _validate_numeric('shares_outstanding',
                                               shares_outstanding, positive=True)
        # None = leverage unknown, treated as 0 (matches fair_value_per_share).
        net_debt = 0.0 if net_debt is None else _validate_numeric('net_debt', net_debt)
        n = _validate_count('n_iterations', n_iterations)
        wacc_tg_corr = _validate_numeric('wacc_tg_corr', wacc_tg_corr, low=-1.0, high=1.0)
        _validate_years(total_years, stage1_years)
        offsets = _stage1_offsets(stage1_offsets, stage1_years)
        if base_sigma is not None:
            base_sigma = _validate_numeric('base_sigma', base_sigma, low=0.0)
        if base_sigma_low is not None:
            base_sigma_low = _validate_numeric('base_sigma_low', base_sigma_low, low=0.0)
    except ValueError as e:
        _py_warnings.warn(f"monte_carlo_dcf input invalid: {e}", RuntimeWarning, stacklevel=2)
        return None

    has_exit = False
    if base_ebitda is not None and exit_multiple is not None:
        try:
            base_ebitda = _validate_numeric('base_ebitda', base_ebitda)
            exit_multiple = _validate_numeric('exit_multiple', exit_multiple, positive=True)
        except ValueError as e:
            _py_warnings.warn(f"monte_carlo_dcf exit-multiple leg skipped: {e}",
                              RuntimeWarning, stacklevel=2)
        else:
            has_exit = base_ebitda > 0

    if growth_sigma is None:
        growth_sigma = _default_growth_sigma(growth_rate)
    if exit_mult_sigma is None and has_exit:
        exit_mult_sigma = exit_multiple * 0.15

    # Four Sobol dimensions regardless of the exit leg, so the GGM draws are
    # identical with and without it (a dropped exit leg = the GGM-only run).
    seed = DEFAULT_SEED if seed is None else int(seed)
    g_sigma = max(growth_sigma, 0.001)
    w_sigma = max(wacc_sigma, 0.001)
    t_sigma = max(tg_sigma, 0.001)
    e_sigma = max(exit_mult_sigma, 1e-3) if has_exit else None

    def evaluate(u):
        return _mc_dcf_eval(
            u, base_fcf=base_fcf, growth_rate=growth_rate, discount_rate=discount_rate,
            terminal_growth=terminal_growth, net_debt=net_debt,
            shares_outstanding=shares_outstanding, has_exit=has_exit,
            base_ebitda=base_ebitda, exit_multiple=exit_multiple,
            g_sigma=g_sigma, w_sigma=w_sigma, t_sigma=t_sigma, e_sigma=e_sigma,
            exit_mult_floor=exit_mult_floor, total_years=total_years,
            stage1_years=stage1_years, wacc_tg_corr=wacc_tg_corr,
            stage1_offsets=offsets, base_sigma=base_sigma or None,
            base_sigma_low=(base_sigma_low or None) if base_sigma else None)

    # A fifth dimension only with base uncertainty, so v1 draws are unchanged.
    dims = 5 if base_sigma else 4
    fv_combined, wacc_floor_rate, n_tg_clipped, n_em_floored = evaluate(
        sobol_uniforms(n, dims, seed))
    exit_floor_rate = n_em_floored / n if has_exit else None

    valid = fv_combined > 0
    n_valid = int(np.sum(valid))
    invalid_rate = 1.0 - n_valid / n
    tg_wall_rate = n_tg_clipped / n
    clip_rate = max(wacc_floor_rate, tg_wall_rate, exit_floor_rate or 0.0)
    if n_valid < n * 0.10:
        return None

    drivers = drivers_first = drivers_total = None
    if attribution:
        names = list(MC_DCF_DRIVERS if has_exit else MC_DCF_DRIVERS[:3])
        cols = list(range(len(names)))          # Sobol column -> eval column
        if base_sigma:
            names.append('base_fcf')
            cols.append(4)

        def f(x):
            # Unused dimensions (the exit leg without one) sit at the median.
            full = np.full((x.shape[0], dims), 0.5)
            full[:, cols] = x
            return evaluate(full)[0]

        first, total = sobol_indices(f, n, len(names), seed ^ _ATTRIBUTION_SEED_XOR)
        if total is not None and total.sum() > 0:
            drivers = {k: float(v) for k, v in zip(names, total / total.sum(), strict=True)}
            drivers_first = {k: float(v) for k, v in zip(names, first, strict=True)}
            drivers_total = {k: float(v) for k, v in zip(names, total, strict=True)}

    # Percentiles over ALL draws — insolvent outcomes are clamped to 0 above,
    # so p10 reflects genuine wipeout risk instead of conditioning on survival
    # (the old survivors-only p10 dropped exactly the bear scenarios a p10 is
    # meant to capture). Central tendency is over all draws for consistency.
    mean_fv = float(np.mean(fv_combined))
    std_fv = float(np.std(fv_combined))
    return {
        'median_fv': float(np.median(fv_combined)),
        'mean_fv': mean_fv,
        'p10_fv': float(np.percentile(fv_combined, 10)),
        'p90_fv': float(np.percentile(fv_combined, 90)),
        'std_fv': std_fv,
        'cv': float(std_fv / mean_fv) if mean_fv > 0 else None,
        'n_valid': n_valid,
        'n_iterations': n,
        'seed': seed,
        # Constraint diagnostics — how hard the walls were forcing the model.
        'invalid_rate': invalid_rate,
        'clip_rate': clip_rate,
        'wacc_floor_rate': wacc_floor_rate,
        'tg_wall_rate': tg_wall_rate,
        'exit_floor_rate': exit_floor_rate,
        'quantiles': fv_quantiles(fv_combined),
        'growth_sigma': g_sigma,
        'base_sigma': base_sigma or None,
        'base_sigma_low': (base_sigma_low or None) if base_sigma else None,
        'drivers': drivers,
        'drivers_first': drivers_first,
        'drivers_total': drivers_total,
    }


def dcf_sensitivity(base_fcf, growth_rate, base_wacc, base_terminal_growth,
                    net_debt, shares_outstanding, years=10, stage1=5,
                    stage1_offsets=None):
    """
    Worksheet Step 5A sensitivity table: WACC ±1% vs terminal growth ±0.5%.
    Uses two-stage DCF (consistent with main valuation).
    Returns dict keyed by (wacc_delta, growth_delta) -> fair value per share.
    """
    wacc_deltas = [-0.01, -0.005, 0.0, 0.005, 0.01]
    growth_deltas = [-0.005, -0.0025, 0.0, 0.0025, 0.005]
    table = {}
    for dw in wacc_deltas:
        for dg in growth_deltas:
            w = base_wacc + dw
            g = base_terminal_growth + dg
            ev = (two_stage_ev(base_fcf, growth_rate, w, g, years, stage1,
                               stage1_offsets=stage1_offsets) if w > g else None)
            fv = fair_value_per_share(ev, net_debt, shares_outstanding)
            table[(round(dw, 4), round(dg, 4))] = fv
    return table


def reverse_dcf(price, fcf, wacc, shares_outstanding, net_debt=0,
                terminal_g=0.03, total_years=10, stage1_years=5,
                growth_range=(-0.30, 0.30), tol=1e-6, max_iter=80,
                base_ebitda=None, exit_multiple=None, stage1_offsets=None):
    """Solve for the implied growth rate that makes DCF fair value equal
    the market price.

    Uses bisection (no scipy dependency) on the same per-share fair value
    run_forward_dcf reports: the GGM leg, plus the exit-multiple leg when
    `base_ebitda` and `exit_multiple` are supplied, blended by
    blend_fair_value_legs. Pass the forward model's own inputs (adjusted
    base FCF, EV→equity bridge as `net_debt`, EBITDA, multiple) so the
    implied growth is comparable with its estimated growth.

    The default range spans decline as well as growth: the forward
    estimate floors at -15%, so a solve floored at 0% blanked the implied
    growth for every stock priced for shrinkage.

    With `stage1_offsets` (the forward model's per-year path), the solve is
    for the long-run stage-1 rate with the path's shape held fixed.
    """
    if (price is None or price <= 0 or fcf is None or fcf <= 0 or
            wacc is None or wacc <= 0 or
            shares_outstanding is None or shares_outstanding <= 0):
        return None

    use_exit = (base_ebitda is not None and base_ebitda > 0
                and exit_multiple is not None and exit_multiple > 0)

    def _fv_at_growth(g):
        # Solver probes are not user inputs: silence the aggressive-growth /
        # negative-growth advisories the model would otherwise emit on every
        # bisection step.
        with _py_warnings.catch_warnings():
            _py_warnings.simplefilter('ignore', RuntimeWarning)
            ev = two_stage_ev(fcf, g, wacc, terminal_g, total_years, stage1_years,
                              stage1_offsets=stage1_offsets)
            fv_ggm = fair_value_leg(ev, net_debt, shares_outstanding)
            fv_exit = None
            if use_exit:
                ev_exit = two_stage_ev_exit_multiple(
                    fcf, g, wacc, terminal_g, base_ebitda, exit_multiple,
                    total_years, stage1_years, stage1_offsets=stage1_offsets)
                fv_exit = fair_value_leg(ev_exit, net_debt, shares_outstanding)
        fv = blend_fair_value_legs(fv_ggm, fv_exit)
        return fv if fv is not None else 0.0

    lo, hi = growth_range
    fv_lo = _fv_at_growth(lo) - price
    fv_hi = _fv_at_growth(hi) - price

    # If both same sign, implied growth is outside range
    if fv_lo * fv_hi > 0:
        # If FV at low growth already exceeds price, implied growth < lo
        if fv_lo > 0:
            return {'implied_growth': lo, 'converged': False}
        # If FV at high growth still below price, implied growth > hi
        return {'implied_growth': hi, 'converged': False}

    for _ in range(max_iter):
        mid = (lo + hi) / 2.0
        fv_mid = _fv_at_growth(mid) - price
        if abs(fv_mid) < tol or (hi - lo) / 2.0 < tol:
            return {'implied_growth': mid, 'converged': True}
        if fv_mid * fv_lo > 0:
            lo = mid
            fv_lo = fv_mid
        else:
            hi = mid

    # Exhausted max_iter without meeting tolerance — report non-convergence.
    return {'implied_growth': (lo + hi) / 2.0, 'converged': False}
