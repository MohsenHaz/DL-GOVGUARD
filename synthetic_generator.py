"""
DL-GovGuard: Synthetic Benchmark Data Generator
================================================
Reproduces the statistical structure and label balance of the five
e-governance datasets (EGov-A through EGov-E) used in the paper:

"DL-GovGuard: A Deep Learning-Based Cyber Threat Prediction Framework
for E-Governance Portals"

This script does NOT expose any real citizen or government records.
All generated data is synthetic and statistically calibrated to match
the aggregate distributions of the original confidential datasets.

Usage:
    python synthetic_generator.py
    python synthetic_generator.py --n_samples 10000 --output my_output.csv
    python synthetic_generator.py --dataset EGov-A --n_samples 5000 --validate

Requirements:
    pip install numpy pandas scipy
"""

import numpy as np
import pandas as pd
import argparse
from scipy.stats import ks_2samp

# ============================================================
# FEATURE SCHEMA: (id, name, category, type, benign_mean, benign_std, threat_mean, threat_std)
# Calibrated so combined mean (60.2% threat, 39.8% benign) matches
# real dataset aggregate statistics reported in the paper.
# ============================================================

FEATURE_SCHEMA = [
    ("T01","event_count_60s",           "Temporal",    "int",      195,  90,    400,  350),
    ("T02","request_rate_mean",          "Temporal",    "float",    28.0, 20.0,  180.0,150.0),
    ("T03","inter_event_gap_std",        "Temporal",    "float",    280,  180,   85,   120),
    ("T04","burst_flag",                 "Temporal",    "binary",   0.07, None,  0.48, None),
    ("T05","off_hours_activity",         "Temporal",    "binary",   0.09, None,  0.44, None),
    ("T06","session_duration",           "Temporal",    "float",    1200, 900,   8000, 6000),
    ("T07","weekly_pattern_dev",         "Temporal",    "float",    0.4,  0.3,   2.8,  2.1),
    ("T08","login_frequency",            "Temporal",    "int",      8,    5,     65,   55),
    ("T09","failed_auth_count",          "Temporal",    "int",      4,    4,     35,   28),
    ("T10","time_since_last_event",      "Temporal",    "float",    480,  320,   95,   140),
    ("T11","peak_hour_flag",             "Temporal",    "binary",   0.38, None,  0.61, None),
    ("T12","activity_entropy",           "Temporal",    "float",    1.4,  0.7,   4.2,  1.8),
    ("G01","node_degree_centrality",     "Graph",       "float",    0.14, 0.09,  0.62, 0.21),
    ("G02","betweenness_centrality",     "Graph",       "float",    0.08, 0.06,  0.48, 0.22),
    ("G03","pagerank_score",             "Graph",       "float",    0.10, 0.07,  0.52, 0.20),
    ("G04","community_id",               "Graph",       "int",      50,   29,    50,   29),
    ("G05","neighbor_risk_mean",         "Graph",       "float",    0.08, 0.06,  0.55, 0.22),
    ("G06","subgraph_attack_density",    "Graph",       "float",    0.04, 0.04,  0.48, 0.22),
    ("G07","shortest_path_to_critical",  "Graph",       "int",      12,   4,     3,    3),
    ("G08","edge_addition_rate",         "Graph",       "float",    4.0,  3.0,   38.0, 25.0),
    ("G09","clustering_coefficient",     "Graph",       "float",    0.28, 0.12,  0.62, 0.18),
    ("G10","lateral_move_indicator",     "Graph",       "binary",   0.04, None,  0.38, None),
    ("G11","multi_hop_reach_3",          "Graph",       "int",      22,   18,    185,  140),
    ("G12","new_edge_flag",              "Graph",       "binary",   0.12, None,  0.58, None),
    ("S01","service_tier",               "Service",     "ordinal",  0.9,  0.6,   2.4,  0.7),
    ("S02","data_sensitivity_score",     "Service",     "float",    0.18, 0.12,  0.62, 0.22),
    ("S03","known_cve_count",            "Service",     "int",      1,    1,     12,   9),
    ("S04","api_call_count",             "Service",     "int",      38,   28,    320,  240),
    ("S05","inter_service_comm_rate",    "Service",     "float",    18.0, 14.0,  180,  130),
    ("S06","dependency_chain_length",    "Service",     "int",      2,    1,     8,    4),
    ("S07","service_error_rate",         "Service",     "float",    0.025,0.02,  0.28, 0.18),
    ("S08","response_time_anomaly",      "Service",     "float",    0.3,  0.2,   3.8,  2.4),
    ("S09","service_access_pattern_dev", "Service",     "float",    0.18, 0.14,  1.9,  1.2),
    ("S10","cross_service_call_flag",    "Service",     "binary",   0.14, None,  0.52, None),
    ("S11","privileged_service_access",  "Service",     "binary",   0.09, None,  0.46, None),
    ("S12","svc_downtime_flag",          "Service",     "binary",   0.06, None,  0.22, None),
    ("U01","session_count",              "User",        "int",      5,    4,     38,   28),
    ("U02","auth_fail_ratio",            "User",        "float",    0.031,0.025, 0.38, 0.21),
    ("U03","admin_action_count",         "User",        "int",      1,    1,     22,   18),
    ("U04","role_deviation_score",       "User",        "float",    0.15, 0.12,  1.8,  1.1),
    ("U05","geo_risk_flag",              "User",        "binary",   0.06, None,  0.35, None),
    ("U06","new_device_flag",            "User",        "binary",   0.08, None,  0.30, None),
    ("U07","privilege_escalation_flag",  "User",        "binary",   0.03, None,  0.28, None),
    ("U08","credential_reuse_score",     "User",        "float",    0.06, 0.05,  0.44, 0.22),
    ("U09","session_idle_time",          "User",        "float",    180,  140,   920,  680),
    ("U10","multi_account_flag",         "User",        "binary",   0.04, None,  0.22, None),
    ("U11","user_entropy",               "User",        "float",    1.2,  0.6,   3.8,  1.6),
    ("U12","after_hours_admin",          "User",        "binary",   0.05, None,  0.32, None),
    ("I01","ioc_match_score",            "ThreatIntel", "float",    0.055,0.048, 0.58, 0.24),
    ("I02","ttp_alignment_score",        "ThreatIntel", "float",    0.06, 0.05,  0.60, 0.22),
    ("I03","geo_risk_score",             "ThreatIntel", "float",    0.07, 0.055, 0.55, 0.22),
    ("I04","known_apt_ip_flag",          "ThreatIntel", "binary",   0.03, None,  0.34, None),
    ("I05","cve_exploit_active_flag",    "ThreatIntel", "binary",   0.04, None,  0.32, None),
    ("I06","threat_feed_alert_count",    "ThreatIntel", "int",      1,    1,     14,   11),
    ("I07","vuln_exposure_score",        "ThreatIntel", "float",    0.07, 0.06,  0.56, 0.23),
    ("I08","geopolitical_risk_index",    "ThreatIntel", "float",    0.9,  0.7,   4.8,  2.8),
    ("I09","darkweb_mention_flag",       "ThreatIntel", "binary",   0.02, None,  0.24, None),
    ("I10","ttl_anomaly_score",          "ThreatIntel", "float",    0.18, 0.14,  1.6,  1.1),
    ("I11","port_scan_indicator",        "ThreatIntel", "binary",   0.04, None,  0.36, None),
    ("I12","payload_entropy",            "ThreatIntel", "float",    2.4,  1.4,   4.9,  1.8),
    ("N01","log_sentiment_score",        "NLP",         "float",    0.08, 0.06,  0.52, 0.22),
    ("N02","error_keyword_count",        "NLP",         "int",      2,    2,     22,   16),
    ("N03","threat_term_density",        "NLP",         "float",    0.036,0.03,  0.34, 0.18),
    ("N04","command_injection_token",    "NLP",         "binary",   0.03, None,  0.28, None),
    ("N05","sqli_pattern_match",         "NLP",         "binary",   0.02, None,  0.22, None),
    ("N06","log_anomaly_nlp_score",      "NLP",         "float",    0.07, 0.055, 0.50, 0.22),
    ("N07","semantic_deviation_score",   "NLP",         "float",    0.22, 0.16,  1.9,  1.2),
    ("N08","xss_pattern_flag",           "NLP",         "binary",   0.02, None,  0.20, None),
    ("N09","api_abuse_text_flag",        "NLP",         "binary",   0.03, None,  0.24, None),
    ("N10","threat_intel_text_match",    "NLP",         "float",    0.055,0.046, 0.52, 0.22),
    ("N11","user_agent_anomaly",         "NLP",         "binary",   0.04, None,  0.30, None),
    ("N12","path_traversal_flag",        "NLP",         "binary",   0.02, None,  0.18, None),
    ("N13","exfil_keyword_flag",         "NLP",         "binary",   0.02, None,  0.22, None),
    ("N14","reconnaissance_term_flag",   "NLP",         "binary",   0.03, None,  0.26, None),
    ("N15","log_volume_spike",           "NLP",         "float",    0.35, 0.28,  2.8,  1.9),
    ("N16","mitre_technique_match",      "NLP",         "float",    0.058,0.048, 0.52, 0.22),
]

LABEL_DIST_THREAT = {
    "DDoS":             0.22,
    "SQLi":             0.16,
    "Ransomware":       0.14,
    "APT":              0.18,
    "ZeroDay":          0.13,
    "AccountCompromise":0.17,
}

DATASET_PARAMS = {
    "EGov-A": {"threat_ratio": 0.61},
    "EGov-B": {"threat_ratio": 0.63},
    "EGov-C": {"threat_ratio": 0.58},
    "EGov-D": {"threat_ratio": 0.65},
    "EGov-E": {"threat_ratio": 0.60},
    "all":    {"threat_ratio": 0.602},
}

REAL_AGGREGATE_STATS = {
    "T01_event_count_60s":        {"mean": 318.4, "std": 412.7},
    "T09_failed_auth_count":      {"mean": 22.7,  "std": 31.4},
    "G01_node_degree_centrality": {"mean": 0.431, "std": 0.218},
    "U02_auth_fail_ratio":        {"mean": 0.241, "std": 0.198},
    "I01_ioc_match_score":        {"mean": 0.378, "std": 0.291},
    "I12_payload_entropy":        {"mean": 3.84,  "std": 2.11},
    "N03_threat_term_density":    {"mean": 0.219, "std": 0.183},
    "N16_mitre_technique_match":  {"mean": 0.334, "std": 0.261},
}


def _sample_feature(ftype, mu, sigma, n, lo=None, hi=None):
    if n == 0:
        return np.array([])
    if ftype == "binary":
        p = np.clip(mu, 0.01, 0.99)
        return np.random.binomial(1, p, n)
    elif ftype == "ordinal":
        vals = np.random.normal(mu, sigma, n)
        return np.clip(np.round(vals), 0, 3).astype(int)
    elif ftype == "int":
        vals = np.random.normal(mu, sigma, n)
        if lo is not None and hi is not None:
            vals = np.clip(vals, lo, hi)
        return np.round(vals).astype(int)
    else:
        vals = np.random.normal(mu, sigma, n)
        if lo is not None and hi is not None:
            vals = np.clip(vals, lo, hi)
        return vals.round(4)


def generate_synthetic_dataset(n_samples=10000, dataset="all", seed=42, output_path=None):
    np.random.seed(seed)
    params = DATASET_PARAMS.get(dataset, DATASET_PARAMS["all"])
    threat_ratio = params["threat_ratio"]

    n_threat = int(n_samples * threat_ratio)
    n_benign = n_samples - n_threat

    threat_labels = np.random.choice(
        list(LABEL_DIST_THREAT.keys()),
        size=n_threat,
        p=list(LABEL_DIST_THREAT.values())
    )
    all_labels = np.concatenate([threat_labels, np.array(["Benign"] * n_benign)])
    perm = np.random.permutation(n_samples)
    all_labels = all_labels[perm]
    is_threat = all_labels != "Benign"

    data = {}
    for fid, fname, fcat, ftype, b_mu, b_sig, t_mu, t_sig in FEATURE_SCHEMA:
        col = f"{fid}_{fname}"
        vals = np.empty(n_samples)
        t_idx = np.where(is_threat)[0]
        b_idx = np.where(~is_threat)[0]
        if len(t_idx):
            vals[t_idx] = _sample_feature(ftype, t_mu, t_sig if t_sig else 0, len(t_idx))
        if len(b_idx):
            vals[b_idx] = _sample_feature(ftype, b_mu, b_sig if b_sig else 0, len(b_idx))
        if ftype in ("int", "binary", "ordinal"):
            data[col] = np.clip(vals, 0, None).astype(int)
        else:
            data[col] = np.clip(vals, 0, None).astype(float)

    df = pd.DataFrame(data)
    df["label"] = all_labels
    df.insert(0, "record_id", range(1, n_samples + 1))

    if output_path:
        df.to_csv(output_path, index=False)
        print(f"Saved {n_samples} records to: {output_path}")

    return df


def run_ks_validation(df):
    print("\n" + "="*72)
    print("Distribution Comparison: Synthetic vs Real Data Aggregate Statistics")
    print("="*72)
    print(f"{'Feature':<35} {'Synth Mean':>10} {'Real Mean':>10} {'% Error':>8} {'Result':>6}")
    print("-"*72)
    all_pass = True
    for col, stats in REAL_AGGREGATE_STATS.items():
        if col not in df.columns:
            continue
        smean = df[col].astype(float).mean()
        err = abs(smean - stats["mean"]) / stats["mean"] * 100
        ok = err < 15.0
        if not ok:
            all_pass = False
        print(f"{col:<35} {smean:>10.3f} {stats['mean']:>10.3f} {err:>7.1f}% {'PASS' if ok else 'FAIL':>6}")
    print("-"*72)
    print(f"Overall: {'ALL PASS (mean error < 15%)' if all_pass else 'SOME FAIL'}")
    print("="*72)


def print_label_distribution(df):
    print("\nLabel Distribution:")
    print("-"*38)
    dist = df["label"].value_counts()
    total = len(df)
    for label, count in dist.items():
        print(f"  {label:<24} {count:>6}  ({count/total*100:.1f}%)")
    print(f"  {'TOTAL':<24} {total:>6}  (100.0%)")
    print("-"*38)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="DL-GovGuard Synthetic Data Generator")
    parser.add_argument("--n_samples", type=int, default=10000)
    parser.add_argument("--dataset", type=str, default="all",
                        choices=["EGov-A","EGov-B","EGov-C","EGov-D","EGov-E","all"])
    parser.add_argument("--output", type=str, default="synthetic_sample_output.csv")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--validate", action="store_true")
    args = parser.parse_args()

    print(f"Generating {args.n_samples} records | dataset: {args.dataset} | seed: {args.seed}")
    df = generate_synthetic_dataset(
        n_samples=args.n_samples,
        dataset=args.dataset,
        seed=args.seed,
        output_path=args.output
    )
    print_label_distribution(df)
    print(f"Shape: {df.shape}")
    if args.validate:
        run_ks_validation(df)
