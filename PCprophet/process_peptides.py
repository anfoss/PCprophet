"""
Peptide level input (-is_pep True): build protein level profiles using the
CCprofiler concept of sibling peptide correlation (SibPepCorr).

Input: one tab separated table per sample (the files listed in -sid) with the
columns protein_id, gene_name, peptide_sequence, followed by the fractions in
order. A peptide shared between proteins lists every candidate protein in
protein_id separated by ';' (search engine protein group style) and the
matching gene names, in the same order, in gene_name.

Steps
1. Rows with the same peptide_sequence (charge states, modifications) are
   summed. In each sample a peptide counts as observed if it has at least
   min_run consecutive non-zero fractions.
2. Proteoforms (COPF-like): the peptides of a protein with >= 4 proteotypic
   peptides are clustered into 2 groups by correlation (average linkage). If
   both groups have >= 2 peptides and mean within-group minus between-group
   correlation reaches pf_score, the protein becomes <id>_pf1 / <id>_pf2 (gene
   <gene>_pf1 / _pf2, pf1 = most intense). This runs before the SibPepCorr
   filter so a minority peptide population is not removed as noise.
   SibPepCorr of a proteotypic peptide is then its mean Pearson correlation with
   the other peptides of the same (proteo)form, computed in every sample where
   it is observed and averaged across samples. Peptides below spc_cutoff are
   removed; so are proteins with a single proteotypic peptide, because a lone
   peptide has no sibling to be checked against.
3. A shared peptide is scored the same way against the retained peptides of
   each candidate protein or proteoform and assigned to the best one if that
   score reaches spc_cutoff; otherwise it is dropped. When none of its candidates kept any
   proteotypic peptide there is nothing to correlate against: with
   keep_unresolved the peptides sharing that candidate set form one protein
   group (ids joined by '|'), filtered by SibPepCorr among themselves.
4. Protein profile = sum of the top_n peptides ranked by total intensity over
   all samples, so every sample is quantified with the same peptides. Proteins
   with fewer than top_n peptides are dropped unless keep_less.

Outputs, in out_dir: one protein level table per sample (PCprophet input
format, same file names), sample_ids.txt pointing at them,
peptide_report.txt with the score and fate of every peptide and
proteoforms.txt listing the proteins split into proteoforms.
Downstream, a reported complex containing a split protein is tested once per
proteoform (generate_complexes.expand_proteoform_variants).
"""
import os
import warnings
import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform

META = ["protein_id", "gene_name", "peptide_sequence"]
GROUP_SEP = "|"
# proteoform label appended to protein_id and gene_name (CDK8 -> CDK8_pf1);
# the pipeline strips it (io_.base_gene) wherever it looks a gene up
PF_TAG = "_pf"


class Sample(object):
    """intensities (peptides x fractions) and observed peptides of one run"""

    def __init__(self, path, inten, observed):
        self.path = path
        self.inten = inten
        self.arr = inten.to_numpy(dtype=float)
        self.pos = {seq: i for i, seq in enumerate(inten.index)}
        self.observed = observed

    def rows(self, peptides):
        return self.arr[[self.pos[p] for p in peptides]]


def observed_mask(arr, min_run):
    """True for rows with at least min_run consecutive non-zero values"""
    if arr.shape[1] < min_run:
        return np.zeros(arr.shape[0], dtype=bool)
    nz = np.nan_to_num(arr) > 0
    return sliding_window_view(nz, min_run, axis=1).all(axis=2).any(axis=1)


def split_candidates(prot, gene):
    """'P1;P2', 'G1;G2' -> [('P1', 'G1'), ('P2', 'G2')]"""
    prots = [p.strip() for p in str(prot).split(";") if p.strip()]
    genes = [g.strip() for g in str(gene).split(";") if g.strip()]
    if len(genes) == 1 and len(prots) > 1:
        genes = genes * len(prots)
    # missing gene names fall back to the protein id
    genes = genes + prots[len(genes):]
    return list(zip(prots, genes[: len(prots)]))


def load_sample(path, min_run):
    df = pd.read_csv(path, sep="\t")
    df = df.loc[:, ~df.columns.str.contains(r"^Unnamed:")]
    missing = [c for c in META if c not in df.columns]
    if missing:
        raise ValueError(f"{path}: peptide tables need the columns {META}, missing {missing}")
    frac = [c for c in df.columns if c not in META]
    for c in frac:
        num = pd.to_numeric(df[c], errors="coerce")
        if num.isna().all() and df[c].notna().any():
            raise ValueError(
                f"{path}: column {c!r} is not numeric. Peptide tables must hold only "
                f"{', '.join(META)} and the fraction columns"
            )
        df[c] = num.fillna(0)
    cands = {}
    for seq, prot, gene in zip(df["peptide_sequence"], df["protein_id"], df["gene_name"]):
        cur = cands.setdefault(seq, [])
        for c in split_candidates(prot, gene):
            if c not in cur:
                cur.append(c)
    inten = df.groupby("peptide_sequence")[frac].sum()
    observed = set(inten.index[observed_mask(inten.to_numpy(dtype=float), min_run)])
    return Sample(path, inten, observed), cands


def _row_means_offdiag(C):
    np.fill_diagonal(C, np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        return np.nanmean(C, axis=1)


def sibpepcorr(members, samples):
    """
    members: entity -> peptides. Returns peptide -> mean correlation with its
    siblings, computed per sample over observed peptides, averaged over samples
    """
    vals = {}
    for smp in samples:
        for peps in members.values():
            p = [s for s in peps if s in smp.observed]
            if len(p) < 2:
                continue
            with np.errstate(invalid="ignore", divide="ignore"):
                C = np.corrcoef(smp.rows(p))
            for s, v in zip(p, _row_means_offdiag(C)):
                if np.isfinite(v):
                    vals.setdefault(s, []).append(v)
    return {s: float(np.mean(v)) for s, v in vals.items()}


def corr_to_reference(seq, refs, samples):
    """mean correlation of peptide seq with the reference peptides refs"""
    per = []
    for smp in samples:
        if seq not in smp.observed:
            continue
        r = [s for s in refs if s in smp.observed]
        if not r:
            continue
        with np.errstate(invalid="ignore", divide="ignore"):
            C = np.corrcoef(smp.rows([seq] + r))
        c = np.atleast_2d(C)[0, 1:]
        c = c[np.isfinite(c)]
        if c.size:
            per.append(c.mean())
    return float(np.mean(per)) if per else np.nan


def corr_matrix(peps, samples):
    """
    Pearson correlation between peptides, averaged over the samples where both
    are observed (NaN for pairs never observed together)
    """
    idx = {p: i for i, p in enumerate(peps)}
    tot = np.zeros((len(peps), len(peps)))
    cnt = np.zeros((len(peps), len(peps)))
    for smp in samples:
        p = [s for s in peps if s in smp.observed]
        if len(p) < 2:
            continue
        with np.errstate(invalid="ignore", divide="ignore"):
            C = np.corrcoef(smp.rows(p))
        sub = np.ix_([idx[s] for s in p], [idx[s] for s in p])
        ok = np.isfinite(C)
        tot[sub] += np.where(ok, C, 0)
        cnt[sub] += ok
    with np.errstate(invalid="ignore", divide="ignore"):
        return tot / cnt


def split_proteoforms(peps, samples, pf_score, min_pep=2):
    """
    COPF-like test: cluster the peptides of one protein into 2 groups by
    correlation (average linkage). The split is kept when both groups have at
    least min_pep peptides and mean within-group minus mean between-group
    correlation reaches pf_score. Returns (groups, score).
    """
    if pf_score is None or len(peps) < 2 * min_pep:
        return [list(peps)], np.nan
    M = corr_matrix(peps, samples)
    D = 1 - np.nan_to_num(M, nan=0.0)
    D = np.clip((D + D.T) / 2, 0, 2)
    np.fill_diagonal(D, 0)
    labels = fcluster(linkage(squareform(D, checks=False), method="average"), 2, criterion="maxclust")
    groups = [[p for p, l in zip(peps, labels) if l == k] for k in sorted(set(labels))]
    if len(groups) < 2 or min(len(g) for g in groups) < min_pep:
        return [list(peps)], np.nan
    same = labels[:, None] == labels[None, :]
    upper = np.triu(np.ones_like(same, dtype=bool), k=1)
    within = M[same & upper]
    between = M[~same & upper]
    within, between = within[np.isfinite(within)], between[np.isfinite(between)]
    if not within.size or not between.size:
        return [list(peps)], np.nan
    score = float(within.mean() - between.mean())
    if score < pf_score:
        return [list(peps)], score
    return groups, score


def resolve_entities(members, genes, samples, total, spc_cutoff, pf_score):
    """
    members: entity -> peptides, genes: entity -> gene name.
    Splits entities into proteoforms (<entity>_pf1, _pf2; pf1 = most intense),
    then keeps peptides by SibPepCorr within each (proteo)form.
    Returns kept {label: peptides}, gene {label: gene}, parent {label: entity},
    score {peptide: SibPepCorr}, rows describing the proteoform splits.
    """
    forms, gene, parent, pf_rows = {}, {}, {}, []
    for ent, peps in members.items():
        groups, sc = split_proteoforms(peps, samples, pf_score)
        if len(groups) == 1:
            forms[ent], gene[ent], parent[ent] = list(peps), genes[ent], ent
            continue
        groups = sorted(groups, key=lambda g: -total.reindex(g).fillna(0).sum())
        for k, g in enumerate(groups, 1):
            lab = f"{ent}{PF_TAG}{k}"
            forms[lab], gene[lab], parent[lab] = g, f"{genes[ent]}{PF_TAG}{k}", ent
            pf_rows.append({"protein_id": ent, "gene_name": genes[ent], "proteoform": lab,
                            "n_peptides": len(g), "proteoform_score": round(sc, 3)})
    score = sibpepcorr(forms, samples)
    kept = {}
    for lab, peps in forms.items():
        ok = [s for s in peps if score.get(s, np.nan) >= spc_cutoff]
        if ok:
            kept[lab] = ok
    return kept, gene, parent, score, pf_rows


def peptides_to_proteins(samples, cands, spc_cutoff=0.2, top_n=2, keep_less=False,
                         keep_unresolved=True, pf_score=0.5):
    """
    returns (chosen, report, proteoforms): chosen maps entity -> (peptides used,
    gene name); report is one row per peptide with its score and fate;
    proteoforms lists the proteins split into proteoforms
    """
    seen = set().union(*[s.observed for s in samples])
    gene_of = {p: g for seq in seen for p, g in cands[seq]}
    cand_prot = {seq: tuple(sorted({p for p, _ in cands[seq]})) for seq in seen}
    total = pd.concat([s.inten.sum(axis=1) for s in samples], axis=1).sum(axis=1)

    unique_members, shared = {}, []
    for seq, ps in cand_prot.items():
        if len(ps) == 1:
            unique_members.setdefault(ps[0], []).append(seq)
        else:
            shared.append(seq)

    # 2. proteoforms, then sibling correlation within each (proteo)form
    kept, gene, parent, score, pf_rows = resolve_entities(
        unique_members, gene_of, samples, total, spc_cutoff, pf_score
    )
    forms_of = {}
    for lab in kept:
        forms_of.setdefault(parent[lab], []).append(lab)

    # 3. shared peptides: best correlating candidate (proteo)form, or a protein group
    assigned, unresolved = {}, {}
    for seq in shared:
        anchored = [lab for p in cand_prot[seq] for lab in forms_of.get(p, [])]
        if not anchored:
            unresolved.setdefault(cand_prot[seq], []).append(seq)
            continue
        s = {lab: corr_to_reference(seq, kept[lab], samples) for lab in anchored}
        s = {lab: v for lab, v in s.items() if np.isfinite(v)}
        if not s:
            continue
        best = max(s, key=s.get)
        score[seq] = s[best]
        if s[best] >= spc_cutoff:
            assigned[seq] = best

    final = {lab: (list(v), gene[lab]) for lab, v in kept.items()}
    for seq, lab in assigned.items():
        final[lab][0].append(seq)
    n_grouped = 0
    if keep_unresolved and unresolved:
        names = {ps: GROUP_SEP.join(ps) for ps in unresolved}
        gkept, ggene, _, gscore, gpf = resolve_entities(
            {names[ps]: v for ps, v in unresolved.items()},
            {names[ps]: GROUP_SEP.join(gene_of[p] for p in ps) for ps in unresolved},
            samples, total, spc_cutoff, pf_score,
        )
        score.update(gscore)
        pf_rows += gpf
        for lab, peps in gkept.items():
            final[lab] = (peps, ggene[lab])
            n_grouped += len(peps)

    # 4. top_n peptides by total intensity over all samples
    chosen = {}
    for ent, (peps, g) in final.items():
        if len(peps) < top_n and not keep_less:
            continue
        top = total.reindex(peps).fillna(0).sort_values(ascending=False).head(top_n).index
        chosen[ent] = (list(top), g)

    used = {s for peps, _ in chosen.values() for s in peps}
    owner = {s: p for p, (peps, _) in final.items() for s in peps}
    report = pd.DataFrame({"peptide_sequence": sorted(seen)})
    report["candidates"] = report["peptide_sequence"].map(lambda s: ";".join(cand_prot[s]))
    report["proteotypic"] = report["peptide_sequence"].map(lambda s: len(cand_prot[s]) == 1)
    report["sibpepcorr"] = report["peptide_sequence"].map(lambda s: score.get(s, np.nan)).round(3)
    report["assigned_to"] = report["peptide_sequence"].map(lambda s: owner.get(s, ""))
    report["used_for_quant"] = report["peptide_sequence"].isin(used)
    proteoforms = pd.DataFrame(pf_rows, columns=["protein_id", "gene_name", "proteoform",
                                                 "n_peptides", "proteoform_score"])

    print(
        f"Peptides: {len(seen)} observed, {sum(len(v) for v in unique_members.values())} proteotypic "
        f"({sum(len(v) for v in kept.values())} pass SibPepCorr >= {spc_cutoff}), "
        f"{len(shared)} shared ({len(assigned)} assigned by correlation, "
        f"{n_grouped} kept in protein groups)"
    )
    print(f"Proteins split into proteoforms: {proteoforms['protein_id'].nunique()}")
    print(f"Entries quantified from the top {top_n} peptides: {len(chosen)} "
          f"({len(final) - len(chosen)} dropped with fewer than {top_n} peptides)")
    return chosen, report, proteoforms


def unique_gene_names(chosen, samples):
    """PCprophet needs unique gene names: keep the most intense entity per gene"""
    total = pd.concat([s.inten.sum(axis=1) for s in samples], axis=1).sum(axis=1)
    best = {}
    for ent, (peps, gene) in chosen.items():
        inten = total.reindex(peps).fillna(0).sum()
        if gene not in best or inten > best[gene][1]:
            best[gene] = (ent, inten)
    keep = {ent for ent, _ in best.values()}
    if len(keep) < len(chosen):
        print(f"{len(chosen) - len(keep)} proteins share a gene name with a more intense one and were dropped")
    return {ent: v for ent, v in chosen.items() if ent in keep}


def runner(sid_path, out_dir="protein_level", spc_cutoff=0.2, top_n=2, min_run=3,
           keep_less=False, keep_unresolved=True, pf_score=0.5):
    """
    convert the peptide tables listed in sid_path into protein tables.
    Returns the path of the new sample ids file pointing at them.
    """
    os.makedirs(out_dir, exist_ok=True)
    sid = pd.read_csv(sid_path, sep="\t")
    files = [os.path.abspath(p) for p in sid["Sample"]]
    samples, cands = [], {}
    for f in files:
        smp, c = load_sample(f, min_run)
        samples.append(smp)
        for seq, cc in c.items():
            cur = cands.setdefault(seq, [])
            cur.extend(x for x in cc if x not in cur)
    if not any(s.observed for s in samples):
        raise ValueError(f"No peptide with {min_run} consecutive non-zero fractions. Check your input")

    chosen, report, proteoforms = peptides_to_proteins(
        samples, cands, spc_cutoff=spc_cutoff, top_n=top_n,
        keep_less=keep_less, keep_unresolved=keep_unresolved, pf_score=pf_score,
    )
    chosen = unique_gene_names(chosen, samples)
    report.to_csv(os.path.join(out_dir, "peptide_report.txt"), sep="\t", index=False)
    proteoforms.to_csv(os.path.join(out_dir, "proteoforms.txt"), sep="\t", index=False)

    new_paths = []
    for smp in samples:
        rows = []
        for ent, (peps, gene) in chosen.items():
            prof = smp.inten.reindex(peps).fillna(0).sum(axis=0)
            rows.append([gene, ent] + prof.tolist())
        out = pd.DataFrame(rows, columns=["gene_name", "protein_id"] + list(smp.inten.columns))
        path = os.path.join(os.path.abspath(out_dir), os.path.basename(smp.path))
        if os.path.abspath(path) == os.path.abspath(smp.path):
            raise ValueError(f"out_dir {out_dir} holds the peptide tables: choose another folder")
        out.to_csv(path, sep="\t", index=False)
        new_paths.append(path)

    # same design as the input, now pointing at the protein tables
    sid_new = sid.copy()
    sid_new["Sample"] = new_paths
    sid_out = os.path.join(out_dir, "sample_ids.txt")
    sid_new.to_csv(sid_out, sep="\t", index=False)
    return sid_out
