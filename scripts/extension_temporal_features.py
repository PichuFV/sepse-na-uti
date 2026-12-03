"""Past-only temporal feature cache; no labels or model fitting are read here."""
from pathlib import Path
import hashlib
import inspect
import json
import warnings
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "derived/extensions/temporal"
VITALS = ["Resp", "HR", "MAP", "Temp", "O2Sat"]
TREND_NAMES = [f"{v}__past6_{stat}" for stat in ("slope", "iqr", "count") for v in VITALS]


def cache_signature(data):
    """Bind cached features to the calculation, source metadata and column order."""
    definition = inspect.getsource(patient_features) + json.dumps([VITALS, TREND_NAMES])
    return {"feature_algorithm_sha256": hashlib.sha256(definition.encode()).hexdigest(),
            "data_metadata_sha256": hashlib.sha256(json.dumps(data["metadata"], sort_keys=True).encode()).hexdigest(),
            "raw_shape": list(data["X"].shape), "raw_feature_names": list(data["feature_names"])}


def cache_matches(metadata, signature, cache, n):
    return (metadata.get("cache_signature") == signature and
            cache["trends"].shape == (n, 15) and cache["bins"].shape == (n, 4) and cache["full"].shape == (n,) and
            cache["trends"].dtype == np.float32 and cache["bins"].dtype == np.float64 and cache["full"].dtype == bool)


def patient_features(current_values):
    """Input columns Resp/HR/MAP/Temp/O2Sat, consecutive observed record hours.

    At t, slopes/IQR/counts use t-5..t (partial early history is allowed).
    A slope or IQR needs >=3 finite measurements. Resp bins use t-11..t,
    oldest first, in four nonoverlapping 3-hour blocks. Before 12 recorded
    hours, the entire pattern history is unavailable, not a negative match.
    """
    values = np.asarray(current_values, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != len(VITALS):
        raise ValueError("Expected N by five ordered vital-sign columns")
    n = len(values)
    if not n:
        return np.empty((0, 15), np.float32), np.empty((0, 4), np.float64), np.empty(0, bool)
    rolling = np.lib.stride_tricks.sliding_window_view(np.vstack((np.full((5, 5), np.nan), values)), 6, axis=0)
    finite = np.isfinite(rolling)
    count = finite.sum(axis=2)
    x = np.arange(6, dtype=float)[None, None, :]
    y = np.where(finite, rolling, 0.)
    sx = (finite * x).sum(axis=2); sy = y.sum(axis=2)
    denominator = count * (finite * x*x).sum(axis=2) - sx*sx
    numerator = count * (x*y).sum(axis=2) - sx*sy
    slope = np.divide(numerator, denominator, out=np.full_like(numerator, np.nan), where=(count >= 3) & (denominator > 0))
    # Fixed six-element windows permit fully vectorized linear quantiles.
    # np.nanquantile otherwise performs millions of small Python-level calls.
    ordered = np.sort(np.where(finite, rolling, np.inf), axis=2)
    quartiles = []
    for q in (.25, .75):
        position = np.maximum(count-1, 0)*q
        lower = np.floor(position).astype(int); upper = np.ceil(position).astype(int)
        a = np.take_along_axis(ordered, lower[..., None], axis=2)[..., 0]
        b = np.take_along_axis(ordered, upper[..., None], axis=2)[..., 0]
        a = np.where(count > 0, a, 0.); b = np.where(count > 0, b, 0.)
        quartiles.append(a+(b-a)*(position-lower))
    iqr = quartiles[1]-quartiles[0]; iqr[count < 3] = np.nan
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        history = np.lib.stride_tricks.sliding_window_view(np.r_[np.full(11, np.nan), values[:, 0]], 12)
        bins = np.nanmedian(history.reshape(n, 4, 3), axis=2)
    full = np.arange(n) >= 11
    bins[~full] = np.nan
    return np.column_stack((slope, iqr, count)).astype(np.float32), bins, full


def pattern_feature(bins, full_history, upper_edge):
    """Frozen Resp upper/upper/upper shape in either adjacent triple of 4 bins."""
    bins = np.asarray(bins)
    upper = np.isfinite(bins) & (bins > upper_edge)  # equality belongs to middle
    match = upper[:, :3].all(axis=1) | upper[:, 1:].all(axis=1)
    value = match.astype(np.float32)
    value[~np.asarray(full_history, bool)] = np.nan
    return value


def fit_resp_edge(primary_ids, primary_resp_medians, fitting_ids):
    """Relearn Part1 tertiles on first-day primary patients in this fitting fold."""
    selected = np.isin(np.asarray(primary_ids), np.asarray(fitting_ids)) & np.isfinite(primary_resp_medians)
    values = np.asarray(primary_resp_medians)[selected]
    if len(values) < 20:
        raise ValueError("Too few fitting-fold primary Resp medians")
    edges = np.quantile(values, [1/3, 2/3], method="linear")
    return {"lower": float(edges[0]), "upper": float(edges[1]), "patient_count": int(len(values)),
            "source": "Observed first-day medians from Part1 primary-cohort patients restricted to fitting-fold patients"}


def build_cache(data):
    OUT.mkdir(parents=True, exist_ok=True)
    signature = cache_signature(data)
    if (OUT / "features_metadata.json").exists():
        metadata = json.loads((OUT / "features_metadata.json").read_text("utf-8"))
        try:
            existing = load_cache()
            if cache_matches(metadata, signature, existing, len(data["y"])):
                return existing
            del existing
        except (ValueError, OSError):
            pass
        print("Rebuilding temporal cache: input, code, shape or dtype signature changed", flush=True)
    n = len(data["y"])
    trends = np.lib.format.open_memmap(OUT / "trends.npy", mode="w+", dtype=np.float32, shape=(n, 15))
    bins = np.lib.format.open_memmap(OUT / "resp_bins.npy", mode="w+", dtype=np.float64, shape=(n, 4))
    full = np.lib.format.open_memmap(OUT / "full_history.npy", mode="w+", dtype=bool, shape=(n,))
    columns = [data["feature_names"].index(v+"__current") for v in VITALS]
    for i, (lo, hi) in enumerate(zip(data["patient_offsets"][:-1], data["patient_offsets"][1:])):
        if hi > lo:
            # Eligible examples are a contiguous prefix; no excluded future row is needed.
            rows = data["recorded_row"][lo:hi]
            if not np.array_equal(rows, np.arange(1, hi-lo+1)):
                raise ValueError("Feature cache requires a consecutive recorded prefix")
            a, b, c = patient_features(data["X"][lo:hi, columns])
            trends[lo:hi] = a; bins[lo:hi] = b; full[lo:hi] = c
        if (i+1) % 10000 == 0:
            print(f"Temporal features: {i+1} patient records", flush=True)
    for x in (trends, bins, full): x.flush()
    metadata = {"rows": n, "cache_signature": signature, "trend_names": TREND_NAMES, "pattern_shape": "Resp upper -> upper -> upper",
                "pattern_positions": [[0,1,2],[1,2,3]], "window": "t-11..t, four consecutive observed-median three-hour bins",
                "source_precision": "Existing verified float32 current-value cache, aggregated in float64",
                "full_history_rows": int(full.sum()), "all_four_resp_bins_observed_rows": int(np.isfinite(bins).all(axis=1).sum())}
    (OUT / "features_metadata.json").write_text(json.dumps(metadata, indent=2)+"\n", encoding="utf-8")
    return load_cache()


def load_cache():
    return {"trends": np.load(OUT / "trends.npy", mmap_mode="r"), "bins": np.load(OUT / "resp_bins.npy", mmap_mode="r"),
            "full": np.load(OUT / "full_history.npy", mmap_mode="r")}


def audit_raw_samples(data, cache):
    """Independent scalar checks against eight original PSV patient records."""
    from audit_data import INDEX
    eligible = np.flatnonzero(np.diff(data["patient_offsets"]) >= 12)
    chosen = eligible[np.linspace(0, len(eligible)-1, 8, dtype=int)]
    tested = []
    for p in chosen:
        path = ROOT / "data" / f"training_set{data['patient_source'][p]}" / f"{data['patient_ids'][p]}.psv"
        raw = np.loadtxt(path, delimiter="|", skiprows=1, ndmin=2)
        lo, hi = map(int, data["patient_offsets"][p:p+2])
        for t in sorted(set([0, 5, 11, hi-lo-1])):
            expected = []
            for stat in ("slope", "iqr", "count"):
                for variable in VITALS:
                    start = max(0, t-5);values = raw[start:t+1, INDEX[variable]];observed = np.isfinite(values)
                    if stat == "count": value = int(observed.sum())
                    elif observed.sum() < 3: value = np.nan
                    elif stat == "slope": value = np.polyfit(raw[start:t+1,INDEX["ICULOS"]][observed],values[observed],1)[0]
                    else: value = np.quantile(values[observed],.75)-np.quantile(values[observed],.25)
                    expected.append(value)
            np.testing.assert_allclose(cache["trends"][lo+t],expected,rtol=2e-5,atol=2e-5,equal_nan=True)
            if t >= 11:
                actual=[]
                for start in range(t-11,t+1,3):
                    values=raw[start:start+3,INDEX["Resp"]];values=values[np.isfinite(values)]
                    actual.append(np.median(values) if len(values) else np.nan)
                np.testing.assert_allclose(cache["bins"][lo+t],actual,rtol=2e-5,atol=2e-5,equal_nan=True)
            tested.append({"patient_id":str(data["patient_ids"][p]),"source":str(data["patient_source"][p]),"recorded_row":t+1})
    return {"passed":True,"raw_records":len(chosen),"checked_hours":len(tested),"rows":tested,
            "precision_tolerance":2e-5,"method":"Independent source PSV median/quantile/polyfit calculations on original ICU coordinates; cache begins with verified float32 current values"}
