import re
import numpy as np
import pandas as pd
import networkx as nx
import itertools
from sklearn.mixture import GaussianMixture

from PCprophet.io_ import base_gene


def db2ppi(list_sep):
    """
    Read db complexes and convert to PPI graph for faster querying.
    """
    ppi_db = nx.Graph()
    # proteoform labels are dropped: CDK8_PF1-MED12 supports CDK8-MED12
    for members in list_sep:
        for pairs in itertools.combinations(members.split("#"), 2):
            ppi_db.add_edge(base_gene(pairs[0]).upper(), base_gene(pairs[1]).upper())
    ppi_db.remove_edges_from(nx.selfloop_edges(ppi_db))
    return ppi_db


def overlap_net(ppi_network, mb, over=0.5):
    """
    Calculates overlap between a PPI network and a complex (list of proteins).
    Returns True if >=over fraction of pairs are present in network.
    """
    mb = [base_gene(m).upper() for m in re.split(r"#", mb)]
    if len(mb) < 2:
        return True
    match, nomatch = 0, 0
    for pairs in itertools.combinations(mb, 2):
        if ppi_network.has_edge(pairs[0], pairs[1]):
            match += 1
        else:
            nomatch += 1
    return (match / (nomatch + match)) >= over


def calc_pdf(decoy):
    """
    Fit 2-component Gaussian Mixture to decoy scores.
    Used for fallback FDR estimation when not enough db hits are present.
    """
    X = decoy.reshape(-1, 1)
    clf = GaussianMixture(
        n_components=2,
        covariance_type="full",
        tol=1e-6,
        max_iter=500,
        random_state=42,
    )
    clf.fit(X)
    labels = clf.predict(X).reshape(-1, 1)
    return np.hstack((X, labels))


def split_posterior(X):
    """
    Split classes into TP-like and FP-like distributions after GMM fit.
    Ensure TP is the higher-scoring distribution.
    """
    d0 = X[X[:, 1] == 0][:, 0]
    d1 = X[X[:, 1] == 1][:, 0]
    if np.mean(d0) > np.mean(d1):
        return d0, d1
    else:
        return d1, d0


def fdr_from_pep(tp, fp, points=None, target_fdr=0.5):
    """
    Estimate FDR from TP and FP distributions.
    FDR(p) = #FP >= p / (#FP >= p + #TP >= p)
    returns the FDR at each of `points` (default: fp) and the score cutoff
    reaching target_fdr (inf if no score reaches it).
    """
    if points is None:
        points = fp
    if tp.size == 0 and fp.size == 0:
        return np.array([]), 0

    # Evaluate FDR on the union of TP/FP score thresholds (descending)
    thresholds = np.sort(np.unique(np.concatenate([tp, fp])))[::-1]
    tp_counts = np.array([(tp >= t).sum() for t in thresholds], dtype=float)
    fp_counts = np.array([(fp >= t).sum() for t in thresholds], dtype=float)
    fdr_curve = np.where(tp_counts + fp_counts > 0, fp_counts / (tp_counts + fp_counts), 1.0)
    # enforce monotonicity from high score to low score
    fdr_curve = np.minimum.accumulate(fdr_curve[::-1])[::-1]

    # FDR at score s is the FDR at the smallest threshold >= s
    asc_thr, asc_fdr = thresholds[::-1], fdr_curve[::-1]
    idx = np.clip(np.searchsorted(asc_thr, points, side='left'), 0, asc_thr.size - 1)
    fdr = asc_fdr[idx]

    below = thresholds[fdr_curve <= target_fdr]
    cutoff = below[-1] if below.size else np.inf
    return fdr, cutoff


def assign_fdr_to_complexes(complexes, db, target_fdr):
    """
    Assign cumulative monotonic FDR to complexes based on GO score.
    
    complexes: pd.DataFrame with columns ['protein_id', score_col, 'members']
               - 'members' must be iterable (list of proteins)
    db: networkX reference network (e.g., CORUM or GO-derived)
    target_fdr: if provided, filter complexes at this cutoff
    """
    # mark if in reference db
    complexes["in_db"] = complexes["members"].apply(lambda m: overlap_net(db, m))

    # sort by score (high → low)
    complexes = complexes.sort_values('TOTS', ascending=False, ignore_index=False)


    # cumulative TP/FP counts
    in_db = complexes["in_db"].astype(bool)
    complexes["tp_cum"] = in_db.cumsum()
    complexes["fp_cum"] = (~in_db).cumsum()
    # tied scores are one threshold: give every member of a tie the counts at the
    # end of its group, so the FDR does not depend on row order within the tie
    complexes[["tp_cum", "fp_cum"]] = complexes.groupby("TOTS", sort=False)[
        ["tp_cum", "fp_cum"]
    ].transform("max")

    # raw cumulative FDR
    complexes["fdr_raw"] = complexes["fp_cum"] / (complexes["tp_cum"] + complexes["fp_cum"])

    # enforce monotonic non-decreasing FDR
    complexes["fdr"] = np.minimum.accumulate(complexes["fdr_raw"][::-1])[::-1]

    # if filtering at target_fdr
    if target_fdr is not None:
        selected = complexes[complexes["fdr"] <= target_fdr].copy()
    else:
        selected = complexes

    return complexes, selected



def filter_hypo(combined, go_cutoff):
    """
    Filter out hypotheses below the GO cutoff.
    """
    before = combined[combined['reported'] != 1].shape[0]
    mask = (combined["reported"] != 1) & (combined["TOTS"] < go_cutoff)
    filt = combined.drop(combined[mask].index)
    after = filt[filt['reported'] != 1].shape[0]
    print(f"Number of positive hypotheses before filtering: {before}")
    print(f"Number of positive hypotheses after filtering: {after}")
    return filt


def eval_complexes(cmplx):
    """
    Decide which db complexes to use for FDR estimation.
    Use positives if >50, else all reported.
    """
    if cmplx[(cmplx["is_complex"] == "Yes") & (cmplx["reported"] == 1)].shape[0] > 50:
        return cmplx[(cmplx["is_complex"] == "Yes") & (cmplx["reported"] == 1)]
    elif cmplx[cmplx["reported"] == 1].shape[0] > 0:
        return cmplx[cmplx["reported"] == 1]
    else:
        return pd.DataFrame()


def fdr_from_GO(cmplx_comb, target_fdr, fdrfile):
    """
    Use db-annotated complexes to estimate FDR for hypotheses.
    Returns:
      - filtered complexes (above cutoff)
      - FDR curve dataframe
      - complexes dataframe with per-complex FDR
    """
    pos = cmplx_comb[cmplx_comb["is_complex"] == "Yes"]
    hypo = pos[(pos["reported"] != 1) & (pos["TOTS"] > 0)]
    db_use = eval_complexes(cmplx_comb)
    if target_fdr > 0 and not hypo.empty:
        # FDR is estimated on the scored positive hypotheses only. Reported
        # complexes are in the reference network by construction and would be
        # counted as true positives, making the FDR look lower than it is.
        if db_use.empty:
            print("Not enough reported complexes for FDR estimation, using GMM model")
            go_hypo = hypo["TOTS"].values
            if np.unique(go_hypo).shape[0] < 2:
                print("GO term mapping failed. No FDR control performed.")
                cmplx_comb["fdr"] = 0
                return filter_hypo(cmplx_comb, 0), pd.DataFrame(), cmplx_comb
            predicted = calc_pdf(go_hypo)
            tp, fp = split_posterior(predicted)
            # fdr evaluated at every hypothesis' own GO score
            hypo_fdr, go_cutoff = fdr_from_pep(
                tp=tp, fp=fp, points=go_hypo, target_fdr=target_fdr
            )
            hypo_fdr = pd.Series(hypo_fdr, index=hypo.index)
        else:
            # use cumulative FDR assignment
            ppi_db = db2ppi(db_use["members"])
            hypo_with_fdr, selected = assign_fdr_to_complexes(
                hypo.copy(), ppi_db, target_fdr=target_fdr
            )
            hypo_fdr = hypo_with_fdr["fdr"]
            # no hypothesis reaches the target FDR: none should be kept
            go_cutoff = selected["TOTS"].min() if not selected.empty else np.inf

        df_out = pd.DataFrame({"score": hypo.loc[hypo_fdr.index, "TOTS"], "fdr": hypo_fdr})
        df_out = df_out.drop_duplicates().sort_values("score", ascending=False)
        df_out.to_csv(fdrfile, sep="\t", index=False)

        # per-complex fdr: set for scored hypotheses, NaN (later 0) otherwise
        complexes_with_fdr = cmplx_comb.copy()
        complexes_with_fdr["fdr"] = np.nan
        complexes_with_fdr.loc[hypo_fdr.index, "fdr"] = hypo_fdr.values

        filtered = filter_hypo(cmplx_comb, go_cutoff)
        return filtered, df_out, complexes_with_fdr
    else:
        print("No FDR control performed")
        cmplx_comb["fdr"] = 0
        return filter_hypo(cmplx_comb, 0), pd.DataFrame(), cmplx_comb
