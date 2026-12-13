# scripts/param_set.py
"""ParamSet: overridable parameter sets for the stock analysis pipeline.

A ParamSet is a plain dict mapping parameter names to values.
``default_params()`` returns the current config.py constants.
``merge_params(overrides)`` merges user overrides on top of defaults.
``validate_params(params)`` checks constraints (weight sums, ranges).

When no overrides are given, the pipeline behaves identically to the
hardcoded-constant path.
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts.config import (
    ERP, TERMINAL_GROWTH_RATE, MIN_MARKET_CAP, WACC_FLOOR, WACC_CAP,
    GROWTH_WEIGHT_FCF, GROWTH_WEIGHT_REV,
    GROWTH_WEIGHT_ANALYST_ST, GROWTH_WEIGHT_ANALYST_LT,
    GROWTH_WEIGHT_EARNINGS_G, GROWTH_WEIGHT_FUNDAMENTAL,
    SURPRISE_THRESHOLD, SURPRISE_UPLIFT, MARGIN_TREND_SENSITIVITY,
    CAPEX_DA_THRESHOLD, EXCESS_CAPEX_ADDBACK, YIELD_CEILING_MULT,
    HYPER_GROWTH_YIELD, HYPER_GROWTH_CAP,
    ANALYST_HAIRCUT, FALLBACK_GROWTH, DCF_YEARS, DCF_STAGE1,
    EXIT_MULT_DIVERGENCE_THRESHOLD, EXIT_MULT_DEFAULT_EV_EBITDA,
    EXIT_MULT_MIN, EXIT_MULT_MAX,
    MC_ITERATIONS, MC_GROWTH_SIGMA_RATIO, MC_GROWTH_SIGMA_FLOOR, MC_WACC_SIGMA,
    MC_ERP_SIGMA, MC_DISCOUNT_SIGMA_MAX,
    MC_TERMINAL_GROWTH_SIGMA, MC_EXIT_MULT_SIGMA_RATIO,
    MC_HIGH_DIVERGENCE_SIGMA_MULT, MC_WACC_TG_CORRELATION,
    DDM_HIGH_GROWTH_YEARS, DDM_BLEND_WEIGHT,
    DCF_BLEND_WEIGHT_WITH_DDM, DDM_DIVERGENCE_THRESHOLD,
    BLEND_TRIGGER, BLEND_DCF_WEIGHT, BLEND_MULT_WEIGHT, BLEND_CONFLICT_RATIO,
    SCORE_WEIGHT_VALUATION, SCORE_WEIGHT_QUALITY,
    SCORE_WEIGHT_MOAT, SCORE_WEIGHT_GROWTH, SCORE_WEIGHT_OWNERSHIP,
    RATING_CAPS_ENABLED, NA_GATES_SCORE_ZERO, MC_PENALTY_ENABLED,
    STALE_GATES_EXCLUDED,
    DCF_GROWTH_MODEL, MC_CONFIDENCE_CUTS,
)


def default_params():
    """Return the default parameter set mirroring config.py constants.

    Returns:
        dict: {param_name: default_value} for every tunable parameter.
    """
    params = {
        # Core valuation assumptions
        'erp': ERP,
        'terminal_growth_rate': TERMINAL_GROWTH_RATE,
        'min_market_cap': MIN_MARKET_CAP,
        'wacc_floor': WACC_FLOOR,
        'wacc_cap': WACC_CAP,

        # Growth estimation weights (6-signal system)
        'growth_weight_fcf': GROWTH_WEIGHT_FCF,
        'growth_weight_rev': GROWTH_WEIGHT_REV,
        'growth_weight_analyst_st': GROWTH_WEIGHT_ANALYST_ST,
        'growth_weight_analyst_lt': GROWTH_WEIGHT_ANALYST_LT,
        'growth_weight_earnings_g': GROWTH_WEIGHT_EARNINGS_G,
        'growth_weight_fundamental': GROWTH_WEIGHT_FUNDAMENTAL,

        # Earnings surprise & margin adjustments
        'surprise_threshold': SURPRISE_THRESHOLD,
        'surprise_uplift': SURPRISE_UPLIFT,
        'margin_trend_sensitivity': MARGIN_TREND_SENSITIVITY,

        # DCF parameters
        'capex_da_threshold': CAPEX_DA_THRESHOLD,
        'excess_capex_addback': EXCESS_CAPEX_ADDBACK,
        'yield_ceiling_mult': YIELD_CEILING_MULT,
        'hyper_growth_yield': HYPER_GROWTH_YIELD,
        'hyper_growth_cap': HYPER_GROWTH_CAP,
        'analyst_haircut': ANALYST_HAIRCUT,
        'fallback_growth': FALLBACK_GROWTH,
        'dcf_years': DCF_YEARS,
        'dcf_stage1': DCF_STAGE1,

        # Exit multiple cross-check
        'exit_mult_divergence_threshold': EXIT_MULT_DIVERGENCE_THRESHOLD,
        'exit_mult_default_ev_ebitda': EXIT_MULT_DEFAULT_EV_EBITDA,
        'exit_mult_min': EXIT_MULT_MIN,
        'exit_mult_max': EXIT_MULT_MAX,

        # Monte Carlo
        'mc_iterations': MC_ITERATIONS,
        'mc_growth_sigma_ratio': MC_GROWTH_SIGMA_RATIO,
        'mc_growth_sigma_floor': MC_GROWTH_SIGMA_FLOOR,
        'mc_wacc_sigma': MC_WACC_SIGMA,
        'mc_erp_sigma': MC_ERP_SIGMA,
        'mc_discount_sigma_max': MC_DISCOUNT_SIGMA_MAX,
        'mc_terminal_growth_sigma': MC_TERMINAL_GROWTH_SIGMA,
        'mc_exit_mult_sigma_ratio': MC_EXIT_MULT_SIGMA_RATIO,
        'mc_high_divergence_sigma_mult': MC_HIGH_DIVERGENCE_SIGMA_MULT,
        'mc_wacc_tg_correlation': MC_WACC_TG_CORRELATION,

        # DDM blending
        'ddm_high_growth_years': DDM_HIGH_GROWTH_YEARS,
        'ddm_blend_weight': DDM_BLEND_WEIGHT,
        'dcf_blend_weight_with_ddm': DCF_BLEND_WEIGHT_WITH_DDM,
        'ddm_divergence_threshold': DDM_DIVERGENCE_THRESHOLD,

        # Post-processing blending
        'blend_trigger': BLEND_TRIGGER,
        # Two-model fair-value conflict (scoring.py); in the params so a
        # change to it moves the scoring fingerprint.
        'fv_blend_conflict_ratio': BLEND_CONFLICT_RATIO,
        'blend_dcf_weight': BLEND_DCF_WEIGHT,
        'blend_mult_weight': BLEND_MULT_WEIGHT,

        # Composite scoring category weights
        'score_weight_valuation': SCORE_WEIGHT_VALUATION,
        'score_weight_quality': SCORE_WEIGHT_QUALITY,
        'score_weight_moat': SCORE_WEIGHT_MOAT,
        'score_weight_growth': SCORE_WEIGHT_GROWTH,
        'score_weight_ownership': SCORE_WEIGHT_OWNERSHIP,

        # Composite-score rating thresholds
        'rating_threshold_buy': 57,
        'rating_threshold_lean': 39,
        'rating_threshold_pass': 25,

        # Whether the critical-condition caps lower the rating (see
        # config.RATING_CAPS_ENABLED); off = rating is the composite bucket.
        'rating_caps_enabled': RATING_CAPS_ENABLED,

        # Whether a gate that cannot apply scores 0 in its category (see
        # config.NA_GATES_SCORE_ZERO); off = category averages over the
        # gates that apply.
        'na_gates_score_zero': NA_GATES_SCORE_ZERO,

        # Whether a gate whose only input is stale leaves its category (see
        # config.STALE_GATES_EXCLUDED); off = it scores 0.
        'stale_gates_excluded': STALE_GATES_EXCLUDED,

        # Whether the DCF Monte Carlo spread discounts the composite (see
        # config.MC_PENALTY_ENABLED); off = the simulation is display only.
        'mc_penalty_enabled': MC_PENALTY_ENABLED,
    }
    # The v2 DCF growth model moves every DCF fair value and the MC labels,
    # so it joins the fingerprint, with a hash of its fitted parameters;
    # under v1 nothing is added and the hash is unchanged.
    if DCF_GROWTH_MODEL != 'v1':
        params['dcf_growth_model'] = DCF_GROWTH_MODEL
        params['dcf_growth_v2_params'] = _growth_v2_params_hash()
        params['mc_confidence_cuts'] = list(MC_CONFIDENCE_CUTS.get(DCF_GROWTH_MODEL, ()))
    return params


def _growth_v2_params_hash():
    import hashlib
    from models.growth_v2 import PARAMS_PATH
    with open(PARAMS_PATH, 'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()[:12]


def merge_params(overrides=None):
    """Return default params with optional overrides applied.

    Args:
        overrides: Optional dict of {param_name: value}.
            Unknown keys raise ``ValueError``.

    Returns:
        dict: Complete parameter set.
    """
    params = default_params()
    if overrides:
        for k, v in overrides.items():
            if k not in params:
                raise ValueError(f"Unknown parameter: '{k}'")
            params[k] = v
    return params


def validate_params(params):
    """Return a list of validation error strings (empty if valid).

    Checks:
    - Composite scoring weights sum to ~1.0
    - Blend weights sum to ~1.0
    - DDM blend weights sum to ~1.0
    - ERP in sensible range [0.02, 0.10]
    - Terminal growth in [0.0, 0.06]
    - Each scoring weight >= 0.05
    - DCF stage1 <= DCF years
    - MC iterations >= 100
    """
    errors = []

    # Scoring weights must sum to 1.0
    sw = (params.get('score_weight_valuation', 0)
          + params.get('score_weight_quality', 0)
          + params.get('score_weight_moat', 0)
          + params.get('score_weight_growth', 0)
          + params.get('score_weight_ownership', 0))
    if abs(sw - 1.0) > 0.01:
        errors.append(f"Scoring weights sum to {sw:.3f}, expected 1.0")

    # Each scoring weight should be >= 0.05
    for key in ('score_weight_valuation', 'score_weight_quality',
                'score_weight_moat', 'score_weight_growth',
                'score_weight_ownership'):
        v = params.get(key, 0)
        if v < 0.05:
            errors.append(f"{key} = {v:.3f} is below minimum 0.05")

    # Rating thresholds
    rb = params.get('rating_threshold_buy', 57)
    rl = params.get('rating_threshold_lean', 39)
    rp = params.get('rating_threshold_pass', 25)
    for key, v in (('rating_threshold_buy', rb),
                   ('rating_threshold_lean', rl),
                   ('rating_threshold_pass', rp)):
        if not (0 <= v <= 100):
            errors.append(f"{key} = {v:.1f} outside valid range [0, 100]")
    if not (rb > rl > rp):
        errors.append(
            "Rating thresholds must satisfy buy > lean > pass")
    rce = params.get('rating_caps_enabled', RATING_CAPS_ENABLED)
    if not isinstance(rce, bool):
        errors.append(f"rating_caps_enabled = {rce!r} must be true or false")
    nz = params.get('na_gates_score_zero', NA_GATES_SCORE_ZERO)
    if not isinstance(nz, bool):
        errors.append(f"na_gates_score_zero = {nz!r} must be true or false")
    sg = params.get('stale_gates_excluded', STALE_GATES_EXCLUDED)
    if not isinstance(sg, bool):
        errors.append(f"stale_gates_excluded = {sg!r} must be true or false")
    mp = params.get('mc_penalty_enabled', MC_PENALTY_ENABLED)
    if not isinstance(mp, bool):
        errors.append(f"mc_penalty_enabled = {mp!r} must be true or false")

    # Blend weights
    bw = params.get('blend_dcf_weight', 0) + params.get('blend_mult_weight', 0)
    if abs(bw - 1.0) > 0.01:
        errors.append(f"Blend weights sum to {bw:.3f}, expected 1.0")

    # DDM blend weights
    dw = (params.get('dcf_blend_weight_with_ddm', 0)
          + params.get('ddm_blend_weight', 0))
    if abs(dw - 1.0) > 0.01:
        errors.append(f"DDM blend weights sum to {dw:.3f}, expected 1.0")

    # ERP range
    erp = params.get('erp', 0)
    if not (0.02 <= erp <= 0.10):
        errors.append(f"ERP {erp:.4f} outside valid range [0.02, 0.10]")

    # Terminal growth range
    tg = params.get('terminal_growth_rate', 0)
    if not (0.0 <= tg <= 0.06):
        errors.append(f"Terminal growth {tg:.4f} outside valid range [0.0, 0.06]")

    # DCF stage1 <= DCF years
    if params.get('dcf_stage1', 0) > params.get('dcf_years', 0):
        errors.append(
            f"dcf_stage1 ({params['dcf_stage1']}) > dcf_years ({params['dcf_years']})")

    # MC iterations
    mc = params.get('mc_iterations', 0)
    if mc < 100:
        errors.append(f"mc_iterations = {mc} is below minimum 100")

    # MC discount-rate / terminal-growth correlation must be a valid coefficient
    rho = params.get('mc_wacc_tg_correlation', 0.0)
    if not (-1.0 <= rho <= 1.0):
        errors.append(f"mc_wacc_tg_correlation = {rho} outside [-1, 1]")

    return errors


def _callable_source(fn):
    """A stable text for a gate's test/score function (never its repr, which
    carries a memory address)."""
    import inspect
    try:
        return inspect.getsource(fn).strip()
    except (OSError, TypeError):
        code = getattr(fn, '__code__', None)
        return code.co_code.hex() if code is not None else getattr(fn, '__name__', '')


def scoring_params_hash(params=None):
    """12-hex fingerprint of the scoring model: every tunable parameter
    (``default_params()``, or *params*) plus the gate definitions in
    scripts/scoring.py (field, weight, direction and the source of each
    test/score function).

    Two snapshots with the same hash were rated by the same model, so the
    backtest can measure each model on its own snapshots instead of pooling
    ratings from different weightings (see backtest.build_measure_summary).
    """
    import hashlib
    import json
    from scripts.scoring import GATES
    gates = [{k: (_callable_source(v) if callable(v) else v)
              for k, v in g._asdict().items()} for g in GATES]
    body = json.dumps({'params': params if params is not None else default_params(),
                       'gates': gates}, sort_keys=True, default=str)
    return hashlib.sha256(body.encode('utf-8')).hexdigest()[:12]


def scoring_fingerprint():
    """``{'params_hash', 'git_sha', 'git_dirty'}`` for a snapshot's
    ``provenance.scoring``.

    git_sha is the checkout the run came from (None outside git) and
    git_dirty whether tracked files had uncommitted changes, so a sha alone
    is not taken for the code that ran. The hash is what the backtest groups
    by, since a commit that does not touch scoring leaves it unchanged. Take
    it when the process starts (analyze_stock._main does): the gate part is
    read from the source files on disk.
    """
    import subprocess
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    def _git(*args):
        try:
            return subprocess.check_output(['git', '-C', repo, *args], text=True,
                                           stderr=subprocess.DEVNULL, timeout=10)
        except (OSError, subprocess.SubprocessError):
            return None

    sha = (_git('rev-parse', 'HEAD') or '').strip() or None
    status = _git('status', '--porcelain', '--untracked-files=no') if sha else None
    return {'params_hash': scoring_params_hash(), 'git_sha': sha,
            'git_dirty': None if status is None else bool(status.strip())}
