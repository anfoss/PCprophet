# !/usr/bin/env python3

import re
import os

import pandas as pd
import numpy as np
from itertools import combinations
import pickle 
from datetime import datetime

import PCprophet.io_ as io


def create_complex_report(comb_df, stoic_df, sid_df, outfile, cal_file=None):
    def rescale_fr(x, fr):
        try:
            return str(round(x["selected_peak"] * fr[x["condition"]] / 72))
        except ValueError:
            return -1

    # drop single protein now
    comb_df = comb_df[comb_df["rf_probability"] != -1]
    comb_df = comb_df.drop(["peaks", "rescaled_int", "raw_int", "member"], axis=1)
    # comb_df has exploded all proteins so rows are duplicated.
    # while most things are the same (GO scores, etc) the problem is that the
    # rf confidence and peak selected is different across various replicates.
    # TBD if keeping replicates info or not
    com = comb_df.groupby(["complex_id", "condition", "replicate"], as_index=False).head(1)
    mrg = pd.merge(stoic_df, com, on=["complex_id", "condition"])
    mrg["is_complex"] = np.where(mrg["rf_probability"] >= 0.5, "positive", "negative")

    # convert the fraction sel to the new one
    fr = dict(zip(sid_df["cond"], sid_df["fr"]))
    mrg["selected_peak"] = mrg.apply(lambda row: rescale_fr(row, fr), axis=1)
    search = []
    for v in mrg["complex_id"]:
        if re.findall(r"^cmplx_+|#cmplx_+", v):
            search.append("novel")
        else:
            search.append("reported")
    mrg["in_database"] = search
    ids = dict(zip(sid_df["cond"], sid_df["short_id"]))
    
    # cal_file is written by collapse for this run only (removed when -cal is not given)
    cal = pd.DataFrame()
    if cal_file and os.path.isfile(cal_file):
        cal = pd.read_csv(cal_file, sep="\t")
    else:
        print("Calibration not provided\nThe MW will not be estimated")

    if len(cal)>0:
        cal['fraction'] = cal['fraction'].astype(int)
        mrg['selected_peak'] = mrg['selected_peak'].astype(int)
        cal = dict(zip(cal['fraction'], cal['molecular_weight_kda']))
        mrg['molecular_weight'] = mrg['selected_peak'].replace(cal)
    else:
        mrg["molecular_weight"] = 0
    
    mrg.rename(columns={"member": "members", 'ratio':'stoichiometry'}, inplace=True)
    mrg["sample_id"] = mrg["condition"].map(ids)
    mrg[["completeness"]] = mrg[["completeness"]].fillna(value=0)
    # add GO terms
    go = pd.read_csv(io.resource_path("meta/go_terms_class.txt"), sep="\t")
    id2name = dict(zip(go["id"], go["names"]))
    with open(io.resource_path('meta/go_gaf.pkl'), "rb") as f:
        gaf = pickle.load(f)


    def go_name(gn, gaf, id2name):
        """
        receive list of GN and converts them back to the gn ontology name
        """
        nm = {"CC": set(), "MF": set(), "BP": set()}
        for g in gn.split(":"):
            g = io.base_gene(g)  # proteoforms share the GO terms of their gene
            for onto in gaf.get(g, ''):
                if onto in ["CC", "MF", "BP"]:
                    {nm[onto].add(x) for x in gaf[g][onto]}
        cc = ";".join([id2name.get(x, x) for x in nm["CC"] if "GO" in x])
        mf = ";".join([id2name.get(x, x) for x in nm["MF"] if "GO" in x])
        bp = ";".join([id2name.get(x, x) for x in nm["BP"] if "GO" in x])
        xx = lambda x: x if x else ""
        return xx(cc), xx(mf), xx(bp)


    cc, mf, bp = [], [], []
    for gn in list(mrg["members"]):
        try:
            c, m, b = go_name(gn, gaf, id2name)
            cc.append(c)
            mf.append(m)
            bp.append(b)
        except ValueError:
            cc.append("")
            mf.append("")
            bp.append("")
    mrg["shared_go_cellular_component"] = cc
    mrg["shared_go_biological_process"] = bp
    mrg["shared_go_molecular_function"] = mf
    
    ### if the complex is reported we 0 the FDR as thiis is not needed
    mrg["fdr"] = np.where(mrg["in_database"] == "reported", 0, mrg["fdr"])
    mrg["is_subcomplex_of"] = mrg.apply(
        lambda row: '' if row["is_subcomplex_of"] == row["complex_id"] else row["is_subcomplex_of"],
        axis=1
    )
    mrg = mrg[mrg['is_complex']=='positive'].copy()
    # proteoform versions of a reported complex are named <complex>@<forms used>:
    # flag the best scoring version per complex, condition and replicate
    # a complex found both as reported and as hypothesis has a merged id
    # 'reported,hypo_...' with the reported id first
    parts = mrg["complex_id"].astype(str).str.split(",").str[0].str.split("@", n=1)
    mrg["base_complex_id"] = parts.str[0]
    mrg["proteoform_variant"] = parts.str[1].fillna("")
    best = mrg.groupby(["base_complex_id", "condition", "replicate"])["rf_probability"].transform("max")
    mrg["best_variant"] = mrg["rf_probability"] == best
    mrg.to_csv(outfile, index=False)
    return mrg


def create_ppi_report(cmplx_report_out, ppi_report_out):
    """
    create ppi report
    """
    df = pd.read_csv(cmplx_report_out)
    df = df[df['is_complex'] == 'positive']
    df = df[['complex_id', 'condition', 'replicate', 'members']]
    df['members'] = df['members'].str.split(':')
    df = df.explode(['members'], ignore_index=True)
    ppi_df = []

    for group_keys, group_df in df.groupby(['complex_id', 'condition', 'replicate']):
        members = list(group_df['members'])        
        for pairs in combinations(members, 2):
            ppi_df.append({
                'complex_id': group_keys[0],
                'condition': group_keys[1],
                'replicate': group_keys[2],
                'proteinA': pairs[0],
                'proteinB': pairs[1],
            })

    ppi_df = pd.DataFrame(ppi_df)
    # deduplicate and aggregate PPIs into complex groups
    ppi_df = ppi_df.groupby(['condition','replicate', 'proteinA', 'proteinB']).agg({
        'complex_id': lambda x: ';'.join(x),
    }).reset_index()
    ppi_df.to_csv(ppi_report_out, index=False)


def stoichiometry(df, q=3):
    """
    Calculate stoichiometry of proteins in a complex using AUC-based intensity 
    around selected peak indices.

    For each protein, the intensity profile ("rescaled_int" column) is parsed into an array.
    The selected peak position ("selected_peak" column) is used to extract a window of values
    ± `q` points around the peak. The area under the curve (AUC) in that window 
    is computed by summing the intensities. Stoichiometry is computed as the ratio 
    of each protein's AUC to the maximum AUC in the same condition and replicate group.

    Parameters
    ----------
    df : pandas.DataFrame
        Input dataframe with the following columns:
        - 'rescaled_int': string of intensity values separated by '#', length =72.
        - 'selected_peak': selected peak index (1-based or 0-based; assumed 0-based here).
        - 'complex_id': complex identifier.
        - 'condition': experimental condition.
        - 'replicate': replicate ID.
        - 'member'  : protein accession or name.
    
    q : int, default=3
        Number of intensity points to include on each side of the selected peak index
        when computing the AUC. Total window size is `2 * flank + 1`.

    Returns
    -------
    df : pandas.DataFrame
        Original dataframe with two new columns:
        - 'PEAK_AUC': summed intensity around the selected peak ± `q`.
        - 'RATIO': stoichiometric ratio normalized to max AUC within (complex_id, condition, replicate).
    
    df_avg : pandas.DataFrame
        Aggregated dataframe with average stoichiometric ratio for each protein across 
        replicates. Columns: ['complex_id', 'condition', 'member', 'ratio'].

    Notes
    -----
    - Index safety is ensured by clipping the bounds of the intensity array.
    - AUC is computed as a simple sum, assuming intensities are already normalized (e.g., 0-1).

    """
    intensity_array = df['rescaled_int'].str.split('#').apply(lambda x: np.array(x, dtype=float))
    sel_index = df['selected_peak'].astype(float).astype(int)
    
    def extract_auc(arr, peak_idx, q=4):
        left = max(0, peak_idx - q)
        right = min(len(arr), peak_idx + q + 1)
        return np.sum(arr[left:right])

    auc_values = [extract_auc(arr, i) for arr, i in zip(intensity_array, sel_index)]
    df['peak_auc'] = auc_values

    group_cols = ['complex_id', 'condition', 'replicate']
    df['ratio'] = df.groupby(group_cols)['peak_auc'].transform(lambda x: x / x.max())
    stoic_avg = df.groupby(['complex_id', 'condition', 'member'])['ratio'].mean().reset_index()
    stoic_avg['ratio'] = stoic_avg['ratio'].round(1).astype(str)
    stoic_avg = stoic_avg.groupby(['complex_id','condition']).agg({
        'ratio': lambda x: ':'.join(x),
        'member': lambda x: ':'.join(x)
    }).reset_index()
    return stoic_avg


def differential_fc(comb_df, sid_df):
    """
    Computes log2 fold changes (log2FC) of protein abundances between experimental conditions and control, 
    and aggregates these values at both the protein and protein complex levels.
    Args:
        comb_df (pd.DataFrame): DataFrame containing at least the columns 'member', 'complex_id', and 'condition', 
            representing protein complex membership and experimental conditions.
        sid_df (pd.DataFrame): DataFrame where each row corresponds to a sample, with columns 'Sample' (file path to 
            quantification data), 'cond' (condition label), and 'repl' (replicate number).
    Returns:
        diff_prot (pd.DataFrame): DataFrame with columns ['complex_id', 'member', 'condition', 'log2fc_protein'], 
            containing log2 fold changes for each protein member in each complex and condition.
        diff_cmplx (pd.DataFrame): DataFrame with columns ['complex_id', 'condition', 'log2fc_protein'], 
            containing mean log2 fold changes at the complex level for each condition.
    Notes:
        - Assumes input sample files contain columns 'protein_id' and 'gene_name', and are tab-separated.
        - Performs median normalization and log2 transformation on protein abundance values.
        - The control condition is assumed to be labeled 'Ctrl'.
        - Ignores infinite and NaN values during normalization.
    """
    
    def log2_fc(subdf):
        tmp = []
        for x in set(subdf['cond']):
            ctrl = subdf[subdf['cond']=='Ctrl']['value'].mean()
            if x != 'Ctrl':
                treat = subdf[subdf['cond']==x]['value'].mean()
                tmp.append([treat - ctrl, x])
        return pd.DataFrame(tmp)

    def subnan(col, q=0.05, shift=1.8, sd=None):

        """
        select lowest k quantile and create downshifted distribution of 1.8 sigma
        returns series with nan sampled from distr
        """
        np.random.seed(0)
        X = col.values
        qs = X[np.where(X <= np.nanquantile(X, q))]
        mu, sigma = np.mean(qs), np.std(qs)
        if sd == None:
            sd = sigma
        X[np.isnan(X)] = np.random.normal(mu - shift * sigma, sd, size=np.isnan(X).sum())
        return X

    prot_df = []
    for fl in sid_df.itertuples():
        tmp_df = pd.read_csv(fl.Sample, sep='\t')
        # combined.txt carries the uppercased gene names of generate_complexes
        tmp_df['gene_name'] = tmp_df['gene_name'].astype(str).str.upper()
        tmp_df.set_index(['protein_id', 'gene_name'], inplace=True)
        tmp_df = tmp_df.sum(axis=1).to_frame('value').reset_index()
        tmp_df['cond_repl'] = fl.cond + '$' + str(fl.repl)
        # 4 columns protein_id, gene_name, value, cond_repl
        prot_df.append(tmp_df)
    prot_df = pd.concat(prot_df)
    prot_df = pd.pivot_table(prot_df, values='value', index=['protein_id', 'gene_name'], columns='cond_repl')
    ## median normalized
    ## to test with other ones? Like median polish / quantile?
    prot_df = np.log2(prot_df)
    prot_df.replace([np.inf, -np.inf], np.nan, inplace=True)
    md = prot_df.mean(axis=0)
    prot_df = prot_df - md + np.median(md)
    ## need to impute nans maybe? for now this 

    prot_df = pd.melt(prot_df.reset_index(), id_vars=['protein_id', 'gene_name'], var_name='cond_repl', value_name='value')
    prot_df = prot_df.reset_index()
    prot_df[['cond', 'repl']] = prot_df['cond_repl'].str.split('$', expand=True)
    ### this guarantees every protein gets a fold change
    prot_df['value'] = subnan(prot_df['value'])

    ### need to be changed to extract pk
    prot_df = prot_df.groupby(['protein_id', 'gene_name']).apply(log2_fc)
    prot_df.columns = ['log2fc_protein', 'cond']
    prot_df = prot_df.reset_index()
    # only need relationships gn -> complex_id -> cond
    tokeep_df = comb_df[['member', 'complex_id', 'condition']].drop_duplicates()
    ## merge into the combined file
    fc_prot = pd.merge(tokeep_df, prot_df, left_on=['member', 'condition'], right_on=['gene_name', 'cond'], how='left')
    fc_prot = fc_prot[['complex_id', 'member', 'gene_name', 'condition', 'log2fc_protein']]
    fc_prot = fc_prot[fc_prot['condition']!='Ctrl']
    fc_prot.drop(['member'], axis=1, inplace=True)
    # now groupby complex and get complex level fc
    fc_cmplx = fc_prot.groupby(['complex_id', 'condition'])['log2fc_protein'].mean()
    fc_cmplx = fc_cmplx.reset_index()
    fc_cmplx = fc_cmplx[~fc_cmplx['complex_id'].str.startswith('cmplx__')]

    #now need to replace condition with sample ids in fc_cmplx
    # then merge using short_id not condition
    tomp = dict(zip(sid_df['cond'], sid_df['short_id']))
    fc_cmplx['condition'] = fc_cmplx['condition'].map(tomp)
    prot_df['condition'] = prot_df['cond'].map(tomp)
    prot_df.drop(['cond', 'level_2', 'protein_id'], axis=1, inplace=True)
    prot_df = prot_df[prot_df['gene_name'].isin(comb_df['member'])]
    return prot_df, fc_cmplx


def differential_dotp(comb_df, sid_df):
    """
    Computes differential dot product (dotp) similarity scores between control and treatment conditions
    for protein complex members, using a square root angle-based metric.
    The function processes a DataFrame of protein complex quantifications, calculates pairwise dotp scores
    between control and treatment replicates for each protein member, and aggregates these scores at both
    the protein and complex levels. The resulting scores represent the average similarity between the
    abundance profiles of proteins (and complexes) in control versus treatment conditions.
    Parameters
    ----------
    comb_df : pandas.DataFrame
        DataFrame containing quantification data for protein complex members. Expected columns include:
        - 'member': protein or gene identifier
        - 'complex_id': complex identifier
        - 'condition': experimental condition (e.g., 'Ctrl', treatment names)
        - 'replicate': replicate identifier
        - 'rescaled_int': string of intensity values separated by '#'
    sid_df : pandas.DataFrame
        DataFrame mapping condition names to short identifiers. Expected columns:
        - 'cond': original condition name
        - 'short_id': short identifier for the condition
    Returns
    -------
    prot_dotp : pandas.DataFrame
        DataFrame with average dotp scores for each protein member and condition.
        Columns: ['gene_name', 'condition', 'dotp']
    cmplx_dotp : pandas.DataFrame
        DataFrame with average dotp scores for each complex and condition.
        Columns: ['condition', 'complex_id', 'dotp']
    Notes
    -----
    - The dotp score is computed using a square root angle metric, which
      measures the similarity between two abundance profiles, normalized to [0,
      1].
    - Only non-control conditions are included in the complex-level aggregation.
    - Condition names are mapped to short identifiers using `sid_df`.
    """
    def angle_sqrt(s1, s2):
        s1 = np.asarray(s1, dtype=np.float64)
        s2 = np.asarray(s2, dtype=np.float64)

        s1 /= s1.sum()
        s2 /= s2.sum()

        sqrt_s1 = np.sqrt(s1)
        sqrt_s2 = np.sqrt(s2)

        sum_cross = np.dot(sqrt_s1, sqrt_s2)
        sum_left = np.dot(sqrt_s1, sqrt_s1)
        sum_right = np.dot(sqrt_s2, sqrt_s2)

        if sum_left == 0 or sum_right == 0:
            return 0.0

        angle = min(1.0, sum_cross / np.sqrt(sum_left * sum_right))  # clamp for safety
        # this has 1- so 1 max differences
        return 1-(1 - (np.arccos(angle) * 2 / np.pi))

    def process_single_protein(subdf):
        ctrl = subdf[subdf['condition'] == 'Ctrl']
        treat = subdf[subdf['condition'] != 'Ctrl']
        
        # If no control or no treatment data, return empty DataFrame with correct columns
        if ctrl.empty or treat.empty:
           return pd.DataFrame({'dotp': pd.Series(dtype='float64'),
                     'condition': pd.Series(dtype='object')})

        ctrl_dict = {
            rep: np.asarray(vals, dtype=np.float64)
            for rep, vals in zip(ctrl['replicate'], ctrl['rescaled_int'])
        }
        treat_dict = {}
        for cond in treat['condition'].unique():
            treat_df = treat[treat['condition'] == cond]
            treat_dict[cond] = {
                rep: np.asarray(vals, dtype=np.float64)
                for rep, vals in zip(treat_df['replicate'], treat_df['rescaled_int'])
            }

        out = []
        for cond, rep_dict in treat_dict.items():
            for rep_treat, treat_vals in rep_dict.items():
                for rep_ctrl, ctrl_vals in ctrl_dict.items():
                    score = angle_sqrt(treat_vals, ctrl_vals)
                    out.append([score, cond])
        if not out:
            return pd.DataFrame({'dotp': pd.Series(dtype='float64'),
                     'condition': pd.Series(dtype='object')})
  
        df_out = pd.DataFrame(out, columns=['dotp', 'condition'])
        return df_out.groupby('condition', as_index=False)['dotp'].mean()

    ## need to rename dds after
    dd = comb_df.drop_duplicates(['member', 'condition', 'replicate']).copy()
    dd['rescaled_int'] = dd['rescaled_int'].str.split('#')
    dd['rescaled_int'] = dd['rescaled_int'].map(lambda lst: np.fromiter((float(x) for x in lst), dtype=np.float64))
    prot_dotp = dd.groupby('member', group_keys=True).apply(process_single_protein).reset_index()
    dd = comb_df[['member', 'complex_id', 'condition']].drop_duplicates().copy()
    dd =dd[dd['member']!=dd['complex_id']]
    dd = dd[dd['condition']!='Ctrl']
    dd = dd[~dd['complex_id'].str.startswith('cmplx__')]
    ### now need to merge complex in there
    cmplx_dotp = pd.merge(dd, prot_dotp, how='left', on=['condition', 'member'])
    cmplx_dotp = cmplx_dotp.groupby(['condition', 'complex_id'], as_index=False)['dotp'].mean()
    
    ## now need to replace condition with dict zip whatever
    tomp = dict(zip(sid_df['cond'], sid_df['short_id']))
    cmplx_dotp['condition'] = cmplx_dotp['condition'].map(tomp)
    prot_dotp['condition'] = prot_dotp['condition'].map(tomp)
    
    ## rename
    prot_dotp.rename(columns={"member": "gene_name"}, inplace=True)
    return prot_dotp, cmplx_dotp


def runner(infile, sample_ids, outf, temp, dif, mode='complex'):
    """
    Executes the differential analysis workflow for protein complexes and proteins.
    This function performs the following steps:
    1. Creates the output directory if it does not exist.
    2. Calculates stoichiometry from the input file and sample information.
    3. Generates complex and protein-protein interaction (PPI) reports.
    4. If only one sample is present, returns True.
    5. Performs differential analysis for complexes and proteins.
    6. Merges and processes results to remove single protein accessions and duplicate entries.
    7. Checks if complexes are assembled in any condition.
    8. Renames columns for clarity and saves differential reports for complexes and proteins.
    Args:
        infile (str): Path to the input file containing data for analysis.
        sample (str): Path to the sample file or sample identifier.
        outf (str): Output directory where results will be saved.
        temp (str): Temporary directory for intermediate files.
        dif (str): Boolean to do or skip differential analysis
    Returns:
        bool: True if only one sample is present, otherwise None.
    """
    print(datetime.now())

    if not os.path.isdir(outf):
        os.makedirs(outf)
        
    # stoichiometry calculation    
    comb = pd.read_csv(infile, sep="\t", low_memory=False)
    # remove single protein
    comb = comb[comb["rf_probability"] != -1]
    stoic_df = stoichiometry(comb, q=3)
    stoic_path = os.path.join(temp, "stoichiometry.txt")
    stoic_df.to_csv(stoic_path, sep="\t", index=False)

    
    sid_df = pd.read_csv(sample_ids, sep="\t")
    comb_df = pd.read_csv(infile, sep="\t", low_memory=False)
    cmplx_report_out = os.path.join(outf, "complex_report.csv")
    ppi_report_out = os.path.join(outf, "ppi_report.csv")
    print("Creating complex report and PPI report")
    create_complex_report(
        comb_df, stoic_df, sid_df, outfile=cmplx_report_out,
        cal_file=os.path.join(temp, "cal_predicted.txt"),
    )
    if mode == 'complex':
        create_ppi_report(cmplx_report_out, ppi_report_out)
    
    ## if there are only controls no differential analysis
    if sid_df["cond"].nunique() == 1 and sid_df["cond"].values[0] == "Ctrl":
        print("No differential analysis performed, only control samples found.")
        return True

    if dif == 'True':    
        
        print(datetime.now())

        print("Performing differential analysis for complexes and proteins...")

        ## now need to have one that is for FC 
        ## make sure these have the same format (protein_name, condition, value for prot level and complex_id, member, condition, value for cmplx level)

        fc_prot, fc_cmplx = differential_fc(comb_df, sid_df)
        dotp_prot, dotp_cmplx = differential_dotp(comb_df, sid_df)
        dif_prot = pd.merge(
            fc_prot, 
            dotp_prot, 
            on=['gene_name', 'condition'], 
            how='outer', 
        )
        dif_prot.to_csv(
            os.path.join(outf, "differential_protein_report.csv"), index=False
        )

        dif_cmplx = pd.merge(
            fc_cmplx, 
            dotp_cmplx, 
            on=['complex_id', 'condition'], 
            how='outer', 
        )

        dif_cmplx.to_csv(
            os.path.join(outf, "differential_complex_report.csv"), index=False
        )

        print(datetime.now())
    return True
