import sys
import os
import re
import hashlib
import networkx as nx
import pandas as pd
import numpy as np
from scipy import cluster
from scipy.sparse import csr_matrix
import uuid
import scipy.ndimage as image
import scipy.signal as signal_processing
from datetime import datetime
from itertools import combinations, product

import PCprophet.io_ as io
import PCprophet.mcl as mc


def impute_namean(ls):
    """
    impute 0s in list with value in between if neighbours are values
    assumption is if data is gaussian mean of sequential points is best
    """
    idx = [i for i, j in enumerate(ls) if j == 0]
    for zr in idx:
        if zr == 0 or zr == (len(ls) - 1):
            continue
        elif ls[zr - 1] != 0 and ls[zr + 1] != 0:
            ls[zr] = (ls[zr - 1] + ls[zr + 1]) / 2
        else:
            continue
    return ls


def resample(signal_l, input_fr, output_fr):
    """
    use linear interpolation
    using endpoint=False gets less noise in the resampled
    """
    scale = output_fr / input_fr
    n = round(len(signal_l) * scale)
    resampled_signal = np.interp(
        np.linspace(0.0, 1.0, n, endpoint=False),
        np.linspace(0.0, 1.0, len(signal_l), endpoint=False),
        signal_l,
    )
    return resampled_signal


def resize(ls, lower=0, upper=1.0):
    """
    rescale list of values from 1 to 0
    """
    if max(ls) == min(ls):
        return [0] * len(ls)
    else:
        ls_std = [(x - min(ls)) / (max(ls) - min(ls)) for x in ls]
        return [(x * (upper - lower) + lower) for x in ls_std]


def center_row(arr, fr_nr="all", smooth=True, stretch=(True, 72), resc=True):
    """
    Apply normalization and transformation to a single array (row) of a DataFrame.
    """
    # copy so imputation does not write back into the caller's matrix
    key = np.array(arr, dtype=float)
    if str(fr_nr) != "all":
        key = key[0:int(fr_nr)]
    if len([x for x in key if x > 0]) < 2:
        return np.nan
    if smooth:
        # smooth the (possibly truncated) key, not the full input row
        key = image.gaussian_filter1d(key, sigma=1, order=0)
    key = impute_namean(key)
    if stretch[0]:
        key = resample(key, len(key), output_fr=stretch[1])
    if resc:
        key = resize(key)
    return key


def complex_from_clusters(idx_to_gn, clusters):
    ids = "ppi"
    data = [
        [str(i+1), f"{ids}_{i+1}", ";".join(str(idx_to_gn[x]) for x in cmplx)]
        for i, cmplx in enumerate(clusters)
    ]
    return pd.DataFrame(data, columns=["complex_id", "complex_name", "subunits_gene_name"])


def rec_mcl(path, out_path=None):
    df = pd.read_csv(path, sep="\t")
    G = nx.from_pandas_edgelist(df, source="protein1", target="protein2")
    G.remove_edges_from(nx.selfloop_edges(G))
    G.remove_nodes_from(list(nx.isolates(G)))
    nodelist = list(G.nodes())
    # need to pass the order or csr matrix is random
    matrix = csr_matrix(nx.to_scipy_sparse_array(G, nodelist=nodelist))

    #matrix is CSR format
    #https://networkx.org/documentation/stable/reference/generated/networkx.convert_matrix.to_scipy_sparse_array.html
    # TODO add weights
    opt = mc.run_mcl(matrix, inflation=optimize_mcl(matrix))
    clusters = mc.get_clusters(opt)
    idx_to_gn = dict(enumerate(nodelist))
    df = complex_from_clusters(idx_to_gn, clusters)
    out_path = out_path or io.resource_path("ppi_db.txt")
    df.to_csv(out_path, sep='\t', index=False)


def generated_db_path(db, kind):
    """
    Path of a database generated from `db` (kind: 'pairs', 'flat' or 'mcl').
    The name carries a hash of db's content, so a different or edited -db never
    reuses a database generated from another input.
    """
    digest = hashlib.md5()
    with open(db, 'rb') as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b''):
            digest.update(chunk)
    stem = os.path.splitext(os.path.basename(db))[0]
    return io.resource_path(f"ppi_db_{kind}_{stem}_{digest.hexdigest()[:12]}.txt")


def ppi_edges_to_complexes(df):
    """
    Convert a PPI edge list into the complex file format expected downstream.
    """
    df = df[['protein1', 'protein2']].copy()
    df['protein1'] = df['protein1'].astype(str)
    df['protein2'] = df['protein2'].astype(str)
    df = df[df['protein1'] != df['protein2']]
    df['complex_id'] = df['protein1'] + "_" + df['protein2']
    df['complex_name'] = df['complex_id']
    df['subunits_gene_name'] = df['protein1'] + ";" + df['protein2']
    return df[['complex_id', 'complex_name', 'subunits_gene_name']]


def flatten_complex_db_to_ppi(df):
    """
    Flatten each complex in a DB into all pairwise PPIs.
    """
    records = []
    for _, row in df.iterrows():
        members = [m for m in str(row['subunits_gene_name']).split(';') if m]
        members = sorted(set(members))
        if len(members) < 2:
            continue
        complex_id = str(row['complex_id'])
        complex_label = str(row.get('complex_name', complex_id))
        for idx, (a, b) in enumerate(combinations(members, 2), start=1):
            records.append({
                'complex_id': f"{complex_id}_pair_{idx}",
                'complex_name': f"{complex_label}_pair_{idx}",
                'subunits_gene_name': f"{a};{b}",
            })
    return pd.DataFrame.from_records(records)


def flatten_mapped_complexes_to_pairs(df):
    """
    Expand mapped complexes (with profiles) into pairwise complexes.
    """
    if df.empty:
        return df
    if 'subunits_gene_name' not in df.columns and 'gene_name' in df.columns:
        df = df.rename(columns={'gene_name': 'subunits_gene_name'})
    value_cols = [c for c in df.columns if c not in ['complex_id', 'subunits_gene_name', 'protein_id']]
    pair_records = []
    for cid, group in df.groupby('complex_id'):
        members = group[['subunits_gene_name', 'protein_id'] + value_cols].to_dict('records')
        if len(members) < 2:
            continue
        for idx, (m1, m2) in enumerate(combinations(members, 2), start=1):
            pair_id = f"{cid}__pair_{idx}"
            for member in (m1, m2):
                rec = {
                    'complex_id': pair_id,
                    'subunits_gene_name': member['subunits_gene_name'],
                    'protein_id': member['protein_id'],
                }
                rec.update({col: member[col] for col in value_cols})
                pair_records.append(rec)
    if not pair_records:
        return pd.DataFrame(columns=df.columns)
    return pd.DataFrame(pair_records, columns=['complex_id', 'subunits_gene_name', 'protein_id'] + value_cols)


def proteoform_combinations(options, vals, max_variants):
    """
    options: one frame per subunit, one row per measured (proteo)form.
    Returns lists of row labels (one per subunit): every combination, or when
    there are more than max_variants, the combination whose forms correlate
    best with the rest of the complex plus each single swap of it.
    """
    n = int(np.prod([len(o) for o in options]))
    if n <= max_variants:
        return [list(c) for c in product(*[list(o.index) for o in options])]
    fixed = [o for o in options if len(o) == 1]
    ref = pd.concat(fixed if fixed else options)[vals].astype(float).mean(axis=0).to_numpy()

    def corr_ref(i, o):
        with np.errstate(invalid='ignore', divide='ignore'):
            c = np.corrcoef(o.loc[i, vals].astype(float).to_numpy(), ref)[0, 1]
        return c if np.isfinite(c) else -1.0

    best = [max(o.index, key=lambda i, o=o: corr_ref(i, o)) for o in options]
    combos = [best]
    for k, o in enumerate(options):
        combos += [best[:k] + [i] + best[k + 1:] for i in o.index if i != best[k]]
    return combos[:max_variants]


def expand_proteoform_variants(df, max_variants=16):
    """
    A database subunit measured as several proteoforms (CDK8_PF1, CDK8_PF2)
    maps all of them to the reported complex. Rather than choosing one up front,
    every proteoform is tested: the complex is expanded into one version per
    combination (one form per subunit), named <complex_id>@<forms used>, and
    each version is scored like any other complex. The report then flags the
    best scoring version (differential.create_complex_report).
    """
    if df.empty:
        return df
    gbase = df['subunits_gene_name'].map(io.base_gene)
    # no proteoform labels: nothing to expand
    if (gbase == df['subunits_gene_name']).all():
        return df
    meta = ['complex_id', 'subunits_gene_name', 'protein_id', 'completeness']
    vals = [c for c in df.columns if c not in meta]
    out = []
    for cid, grp in df.groupby('complex_id', sort=False):
        options = [sub for _, sub in grp.groupby(gbase.loc[grp.index], sort=True)]
        if all(len(o) == 1 for o in options):
            out.append(grp)
            continue
        for combo in proteoform_combinations(options, vals, max_variants):
            version = grp.loc[combo].copy()
            used = [grp.at[i, 'subunits_gene_name'] for o, i in zip(options, combo) if len(o) > 1]
            version['complex_id'] = f"{cid}@{'+'.join(used)}"
            out.append(version)
    return pd.concat(out, ignore_index=True)


def optimize_mcl(matrix):
    """
    return the inflation whose clusters give the highest modularity.
    modularity is scored on the input graph, not on the MCL output matrix.
    """
    newmax = 0
    infl = 0
    for inflation in [i / 10 for i in range(15, 26)]:
        result = mc.run_mcl(matrix, inflation=inflation)
        clusters = mc.get_clusters(result)
        qscore = mc.modularity(matrix=matrix, clusters=clusters)
        if qscore > newmax:
            infl = inflation
            newmax = qscore
    return infl if infl else 2.0


def decondense(df, ids):
    """
    Decondense a linkage matrix into a DataFrame with cluster number and members.
    Returns a DataFrame with columns ['cluster_n', 'members'].
    """
    clusters = {}
    rows = cluster.hierarchy.linkage(df)
    lab = dict(zip(range(len(ids)), ids))
    data = []
    for row in range(rows.shape[0]):
        cluster_n = row + len(ids)
        glob1, glob2 = rows[row, 0], rows[row, 1]
        current = []
        for glob in [glob1, glob2]:
            if glob > (len(ids) - 1):
                current += clusters[glob]
            else:
                current.append(lab[int(glob)])
        clusters[cluster_n] = current
        data.append({'complex_id': cluster_n, 'members': current})
    clst_df = pd.DataFrame(data)
    clst_df['members'] = clst_df['members'].apply(lambda x: x if isinstance(x, list) else [])
    return clst_df.explode('members', ignore_index=True)


def split_peaks(prot_arr, skp=0, width=4):
    """
    Split peaks in prot_arr and return a DataFrame.
    
    Each row is a cleaned array corresponding to a peak.
    The index is 'pr_0', 'pr_1', etc.
    """
    # hardcoded parameters for peak detection
    peaks = signal_processing.find_peaks(prot_arr.values, width=width, prominence=0.3, distance=5)
    left_bases = peaks[1]["left_bases"]
    right_bases = peaks[1]["right_bases"]
    fr_peak = peaks[0]

    rows = {}
    
    # If no or only one peak, return the full array under the original name
    if len(fr_peak) < 2:
        return pd.DataFrame([prot_arr], index=[prot_arr.name], columns=prot_arr.index)
    
    cleaned = []
    name  = []
    for idx, pk in enumerate(fr_peak):
        if pk < 6 or pk > 69:
            continue
        name.append([f"{x}_{idx}" for x in prot_arr.name])
        cleaned.append(fill_zeroes(prot_arr.values, pk, left_bases[idx], right_bases[idx]))

    # every peak was at the edges: keep the full profile instead of an empty frame
    if not cleaned:
        return pd.DataFrame([prot_arr], index=[prot_arr.name], columns=prot_arr.index)

    df =  pd.DataFrame(cleaned, columns=prot_arr.index)
    df[['protein_id', 'gene_name']] = name
    return df.set_index(['protein_id', 'gene_name'], drop=True)


def fill_zeroes(prot, pk, left_base, right_base):
    """
    Zero out values outside the peak window and regions where signal rises after peak.
    Returns an array of the same shape as the input.
    """
    arr = prot.copy()
    out = np.zeros_like(arr)

    # Limit processing to peak window only
    window = arr[left_base:right_base].copy()
    pk_local = pk - left_base  # peak index relative to window

    # Right side (after peak)
    for i in range(pk_local, len(window) - 1):
        if window[i] < window[i + 1]:
            window[i + 1:] = 0
            break

    # Left side (before peak)
    for i in range(pk_local, 0, -1):
        if window[i] < window[i - 1]:
            window[:i - 1] = 0
            break

    out[left_base:right_base] = window
    return out


def collapse_prot(pr_df, max_size=20):
    split, orig = [], {}
    for _, row in pr_df.iterrows():
        peaks = split_peaks(row)
        # split peaks are renamed <id>_<n>; remember the protein they came from
        for key in peaks.index:
            orig[key] = row.name
        split.append(peaks)
    peaks_df = pd.concat(split)
    hypo = decondense(peaks_df, list(peaks_df.index))
    hypo['protein_id'] = [orig[x][0] for x in hypo['members']]
    hypo['gene_name'] = [orig[x][1] for x in hypo['members']]
    hypo.drop(columns=['members'], inplace=True)
    subunits = hypo['complex_id'].value_counts()
    hypo = hypo[hypo['complex_id'].isin(subunits[subunits <= max_size].index)]
    # remove single proteins not sure there are though
    hypo = hypo[hypo['complex_id'].isin(subunits[subunits > 1].index)]

    dd = set(hypo['complex_id'].unique())
    dd = dict(zip(dd, ["hypo_" + str(uuid.uuid4()) for x in dd]))
    hypo['complex_id'] = hypo['complex_id'].map(dd)
    return hypo, peaks_df

#TODO check if this keeps reported first or hypothesis first.
def dedup_complexes(df, max_size=30, min_size=2):
    """
    # Remove duplicate complexes based on identical sets of proteins
    # Step 1: For each complex, get the set of proteins (IDs)
    # Step 2: Find unique sets and assign a canonical complex_id
    # Step 3: Map all complexes with identical protein sets to the canonical complex_id

    # Step 4: Drop duplicates based on canonical_complex_id and protein protein_id
    """
    if df.empty:
        return df
    # Build member sets per complex_id
    members = df.groupby('complex_id')['protein_id'].apply(lambda ids: tuple(sorted(set(ids))))
    # Invert to find complexes with identical member sets and give them a shared canonical id
    member_to_cids = {}
    for cid, prot_tuple in members.items():
        member_to_cids.setdefault(prot_tuple, []).append(cid)
    # reported ids go first so a reported complex identical to a hypothesis
    # keeps a non 'hypo' id (downstream 'reported' is decided by the prefix)
    report_first = lambda c: (str(c).startswith('hypo'), str(c))
    canonical_map = {
        cid: ','.join(sorted(member_to_cids[prot_tuple], key=report_first))
        for prot_tuple, cid_list in member_to_cids.items()
        for cid in cid_list
    }
    df = df.copy()
    df['complex_id'] = df['complex_id'].map(canonical_map)
    df.drop_duplicates(subset=['complex_id', 'protein_id'], inplace=True)
    complex_sizes = df.groupby('complex_id')['protein_id'].nunique()
    keep = complex_sizes[(complex_sizes >= min_size) & (complex_sizes < max_size)].index
    return df[df['complex_id'].isin(keep)]



def runner(infile, db, is_ppi, hypothesis, mode, fr_nr="all"):
    """
    Generate annotated complexes (or pairwise PPIs) and hypotheses ready for feature extraction.

    fr_nr: "all" or number of leading fractions to use (-a)
    mode:
      - "complex": default complex-level flow. If is_ppi is True, cluster the PPI with MCL to
        build a complex DB.
      - "ppi": pairwise flow. If db is a PPI edge list, use it directly; if db is a complex DB
        or hypotheses, flatten them to all pairwise interactions.
    """
    # create subfolder tmp/infile
    print(datetime.now())

    base = io.file2folder(infile, prefix="./tmp/")        
    if not os.path.isdir(base):
        os.makedirs(base)    
    prot = pd.read_csv(infile, sep='\t')
    prot['gene_name'] = prot['gene_name'].apply(lambda x: str.upper(str(x)))
    prot = prot.set_index(['gene_name', 'protein_id'])
    print("Mapping {} to {}".format(infile, db))
    prot = prot.fillna(0)
    #padding preferred to 72. Need to pad to end until 72 so fractions are kept
    #the same number and avoid to distort profiles?
    prot_notnorm = prot.apply(lambda row: center_row(row.values, fr_nr=fr_nr, stretch=(True, 72), smooth=False, resc=False), axis=1)
    # remove rows with NaN values
    prot_notnorm = prot_notnorm.dropna()
    prot_notnorm = prot_notnorm.apply(pd.Series)
    prot_notnorm.to_csv(os.path.join(base, "raw.txt"), sep="\t")
    
    
    # perform normalization
    prot_norm = prot.apply(lambda row: center_row(row.values, fr_nr=fr_nr, stretch=(True, 72)), axis=1)
    prot_norm = prot_norm.dropna()
    prot_norm = prot_norm.apply(pd.Series)
    prot_norm.index.name = "protein_id"
    # create tmp folder and subfolder with name
    # write transf matrix    
    prot_norm.to_csv(os.path.join(base, "transf_matrix.txt"), sep="\t", encoding="utf-8")
    
    label = "PPIs" if mode == "ppi" else "complexes"

    #### reported complexes
    if mode == "ppi":
        ppi_path = generated_db_path(db, "pairs" if is_ppi == "True" else "flat")
        if not os.path.exists(ppi_path):
            if is_ppi == "True":
                db_ppi = pd.read_csv(db, sep='\t')
                db_ppi = ppi_edges_to_complexes(db_ppi)
                print('PPI mode selected, using provided PPI edges directly')
            else:
                db_ppi = pd.read_csv(db, sep='\t')
                db_ppi = flatten_complex_db_to_ppi(db_ppi)
                if db_ppi.empty:
                    print("No pairwise interactions could be generated from the complex database.")
                    sys.exit(1)
                print('PPI mode selected, flattened complex database into pairwise interactions')
            db_ppi.to_csv(ppi_path, sep='\t', index=False)
        else:
            print(f'Found pairwise DB generated from {db} at {ppi_path}, reusing')
        db = ppi_path
    elif is_ppi == "True":
        ppi_path = generated_db_path(db, "mcl")
        if not os.path.exists(ppi_path):
            print('PPI network detected, performing network clustering')
            rec_mcl(db, out_path=ppi_path)
            print('Generated complex database from PPI network')
        else:
            print(f'Found complex DB clustered from {db} at {ppi_path}, reusing')
        db = ppi_path
    
    
    
    db = pd.read_csv(db, sep='\t')
    if 'complex_name' not in db.columns:
        db['complex_name'] = db['complex_id']
    
    ## need to put also gene_name in uppercase
    def build_complex_id(row):
        if str(row['complex_name']) == str(row['complex_id']):
            return str(row['complex_id'])
        return f"{row['complex_name']}_{row['complex_id']}"

    db['complex_id'] = db.apply(build_complex_id, axis=1)
    db = db[db['subunits_gene_name'].apply(lambda x: len(str(x).split(';')) >= 2)]
    db['subunits_gene_name'] = db['subunits_gene_name'].apply(lambda x: [str.upper(y) for y in x.split(';')])
    db = db.explode('subunits_gene_name')
    db = db[['complex_id', 'subunits_gene_name']]

    # Print number of reported complexes/PPIs available
    num_available = db['complex_id'].nunique()
    print(f"{num_available} {label} available")

    prot_norm = prot_norm.reset_index()

    # a database subunit also matches its proteoforms (CDK8 -> CDK8_PF1, CDK8_PF2)
    base_of = prot_norm['gene_name'].map(io.base_gene)
    gn = set(base_of)

    if mode == "complex":
        ## only keep complexes with more than 30% completeness
        ## TODO add as parameter
        prc = 0.3
        cmplt = (
            db.groupby('complex_id')['subunits_gene_name']
            .apply(lambda subunits: sum(g in gn for g in set(subunits)) / len(set(subunits)))
        )
        db['completeness'] = db['complex_id'].map(cmplt.to_dict())
        cmplt = cmplt[cmplt > prc].index
        db = db[db['complex_id'].isin(cmplt)]
    else:
        # For PPI mode just keep pairs where members are present; completeness is binary.
        db = db[db['subunits_gene_name'].isin(gn)]
        db['completeness'] = 1.0
    # db = db.rename(columns={'subunits_gene_name': 'gene_name'})
    db_prot = pd.merge(
        db, prot_norm.assign(base_gene=base_of),
        right_on='base_gene', left_on='subunits_gene_name', how='inner',
    )
    # members are named as measured, i.e. with their proteoform label
    db_prot['subunits_gene_name'] = db_prot['gene_name']
    db_prot = db_prot.drop(columns=['gene_name', 'base_gene'])
    # one version of the complex per proteoform of its subunits, each scored on its own
    db_prot = expand_proteoform_variants(db_prot)
    if mode == "ppi":
        db_prot = flatten_mapped_complexes_to_pairs(db_prot)
    if is_ppi == 'True':
        max_size=30
    else:
        max_size=1000
    db_prot = dedup_complexes(db_prot, max_size=max_size, min_size=2)
    db_prot.to_csv(os.path.join(base, "ann_cmplx.txt"), sep="\t", index=False)
    # Print number of mapped complexes/PPIs
    num_mapped = db_prot['complex_id'].nunique()
    if num_mapped == 0:
        print(f"No {label} could be mapped to {infile}. Please check your input files.")
        sys.exit(1)
    print(f"Number of {label} mapped: {num_mapped}")
    
    
    #### hypothesis generation
    if hypothesis == "all":
        print("Generating hypothesis for {}".format(infile))
        hypo, df_s = collapse_prot(prot_norm.set_index(['protein_id', 'gene_name'], drop=True), max_size=20)
        df_s.to_csv(os.path.join(base, "splitted_transf.txt"), sep="\t")
        base = io.file2folder(infile, prefix="./tmp/")
        hypo_prot = pd.merge(hypo, prot_norm, on=['gene_name', 'protein_id'], how='inner')
        hypo_prot.to_csv(os.path.join(base, "hypo.txt"), sep="\t", index=False)
        hypo_prot = dedup_complexes(hypo_prot, max_size=20, min_size=2)
        hypo_prot = hypo_prot.rename(columns={'gene_name': 'subunits_gene_name'})
        print(f"Number of hypothesis generated: {hypo_prot['complex_id'].nunique()}")
        if mode == "ppi":
            hypo_prot = flatten_mapped_complexes_to_pairs(hypo_prot)
        merged = pd.concat([db_prot, hypo_prot])
        merged = dedup_complexes(merged, max_size=1000, min_size=2)
        print(f"Total number of {label} (reported + hypothesis): {merged['complex_id'].nunique()}")
        merged.to_csv(os.path.join(base, "cmplx_combined.txt"), sep="\t", index=False)
    else:
        db_prot.to_csv(os.path.join(base, "cmplx_combined.txt"), sep="\t", index=False)
    return True

