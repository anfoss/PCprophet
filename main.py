#!/usr/bin/env python3

import argparse
import configparser
import sys
import os
import platform
import numpy as np
from datetime import datetime
import pandas as pd

# modules
from PCprophet import io_ as io
from PCprophet import collapse as collapse
from PCprophet import features_and_prediction as features_and_prediction
from PCprophet import differential as differential
from PCprophet import generate_complexes as generate_complexes
from PCprophet import process_peptides as process_peptides

from PCprophet import validate_input as validate


class ParserHelper(argparse.ArgumentParser):
    def error(self, message):
        sys.stderr.write('error: %s\n' % message)
        self.print_help()
        sys.exit(2)


class Tee:
    def __init__(self, stream, logfile=None):
        self.stream = stream
        self.logfile = logfile

    def write(self, message):
        self.stream.write(message)
        self.stream.flush()
        if self.logfile:
            self.logfile.write(message)
            self.logfile.flush()


    def flush(self):
        self.stream.flush()
        if self.logfile:
            self.logfile.flush()


def get_os():
    return platform.system()


def create_config():
    '''
    parse command line and create .ini file for configuration
    '''
    parser = ParserHelper(description='Protein Complex Prophet argument')
    parser.add_argument(
        '-db',
        help='protein complex database from CORUM or ppi network in STRING format',
        dest='database',
        action='store',
        default='meta/corum_allComplexes.txt',
    )
    # maybe better to add function for generating a dummy sample id?
    parser.add_argument(
        '-sid',
        help='sample ids file',
        dest='sample_ids',
        default='sample_ids.txt',
        action='store',
    )
    parser.add_argument(
        '-output',
        help='outfile folder path',
        dest='out_folder',
        default=r'./Output',
        action='store',
    )
    # TODO change tmp to Output/tmp check resource_path important for windows
    parser.add_argument(
        '-cal',
        help='calibration file no headers tab delimited fractiosn to mw in KDa',
        dest='calibration',
        default='None',
        action='store',
    )
    parser.add_argument(
        '-mw_uniprot',
        help='Molecular weight from uniprot',
        dest='mwuni',
        default='None',
        action='store',
    )
    parser.add_argument(
        '-is_ppi',
        help='is the -db a protein protein interaction database',
        dest='is_ppi',
        action='store',
        default='False',
        choices=['True', 'False'],
    )
    parser.add_argument(
        '-a',
        help='use all fractions [1,X]',
        dest='all_fract',
        action='store',
        default='all',
    )
    parser.add_argument(
        '-use',
        help='merge using all complexes or reference only',
        dest='merge',
        action='store',
        choices=['all', 'reference'],
        default='all',
    )
    parser.add_argument(
        '-is_pep',
        help='peptide level data analysis',
        dest='peptide',
        action='store',
        choices=['True', 'False'],
        default='False',
    )
    parser.add_argument(
        '-spc',
        help='peptide mode: sibling peptide correlation cutoff (CCprofiler SibPepCorr)',
        dest='spc_cutoff',
        action='store',
        default=0.2,
        type=float,
    )
    parser.add_argument(
        '-pf_score',
        help='peptide mode: min proteoform score (within - between peptide correlation) '
             'to split a protein into proteoforms; above 2 disables splitting',
        dest='pf_score',
        action='store',
        default=0.5,
        type=float,
    )
    parser.add_argument(
        '-top_n',
        help='peptide mode: number of most intense peptides summed into a protein profile',
        dest='top_n',
        action='store',
        default=2,
        type=int,
    )
    parser.add_argument(
        '-mode',
        help='complex or ppi mode',
        dest='mode',
        action='store',
        choices=['complex', 'ppi'],
        default='complex',
    )
    parser.add_argument(
        '-fdr',
        help='false discovery rate for novel complexes',
        dest='fdr',
        action='store',
        default=0.7,
        type=float,
    )
    parser.add_argument(
        '-co',
        help='collapse mode',
        choices=['GO', 'CAL', 'SUPER', 'PROB', 'NONE', 'eCAL'],
        dest='collapse',
        default='GO',
        action='store',
    )
    parser.add_argument(
        '-dif',
        help='Perform differential analysis',
        dest='dif',
        action='store',
        default=True,
    )
    parser.add_argument('-v', dest='verbose', help='Verbose', action='store', default=1, type=int)
    parser.add_argument('-skip',
                        dest='skip',
                        help='Skip feature generation and complex prediction step',action='store',
                        default=False)
    args = parser.parse_args()

    # deal with numpy warnings and so on
    if args.verbose == 0:
        np.seterr(all='ignore')
    else:
        pass
        # print them

    # create config file
    config = configparser.ConfigParser()
    config['GLOBAL'] = {
        'db': args.database,
        'sid': args.sample_ids,
        'go_obo': io.resource_path("meta/go_graph.graphml"),
        'sp_go': io.resource_path("meta/go_gaf.pkl"),
        'rf': io.resource_path("meta/rf_allneg.pkl"),
        'output': args.out_folder,
        'cal': args.calibration,
        'mw': args.mwuni,
        'temp': r'./tmp',
        'skip': args.skip,
        'is_pep': args.peptide,
        'diff': args.dif,
        'mode': args.mode,
    }
    config['PREPROCESS'] = {
        'is_ppi': args.is_ppi,
        'all_fract': args.all_fract,
        'merge': args.merge,
        'spc_cutoff': args.spc_cutoff,
        'top_n': args.top_n,
        'pf_score': args.pf_score,
    }
    config['POSTPROCESS'] = {'fdr': args.fdr, 'collapse_mode': args.collapse}
    # create config ini file for backup
    with open('ProphetConfig.conf', 'w') as conf:
        config.write(conf)
    return config


def check_options(config):
    """
    fail early (before preprocessing) on option combinations that cannot work
    """
    fr = config['PREPROCESS']['all_fract']
    if fr != 'all' and not (fr.isdigit() and int(fr) > 1):
        raise ValueError(f"-a must be 'all' or a number of fractions > 1, got {fr!r}")
    if config['POSTPROCESS']['collapse_mode'] == 'CAL':
        if not (os.path.isfile(config['GLOBAL']['cal']) and os.path.isfile(config['GLOBAL']['mw'])):
            raise ValueError("collapse mode CAL needs both -cal and -mw_uniprot files")
    if config['GLOBAL'].get('is_pep', 'False') == 'True':
        if not -1 <= float(config['PREPROCESS'].get('spc_cutoff', 0.2)) <= 1:
            raise ValueError("-spc must be a correlation between -1 and 1")
        if int(config['PREPROCESS'].get('top_n', 2)) < 1:
            raise ValueError("-top_n must be at least 1")
        if float(config['PREPROCESS'].get('pf_score', 0.5)) <= 0:
            raise ValueError("-pf_score must be > 0 (above 2 disables proteoform splitting)")


def peptide_input(config):
    """
    -is_pep True: turn the peptide tables listed in -sid into protein tables
    (sibling peptide correlation, process_peptides.py) and point the run at them.
    With -skip True the protein tables from the previous run are reused.
    """
    if config['GLOBAL'].get('is_pep', 'False') != 'True':
        return
    out_dir = os.path.join(config['GLOBAL']['output'], 'protein_level')
    new_sid = os.path.join(out_dir, 'sample_ids.txt')
    if config['GLOBAL']['skip'] == 'False':
        print('Processing peptide level data to protein level data')
        for fl in pd.read_csv(config['GLOBAL']['sid'], sep='\t')['Sample']:
            validate.InputTester(fl, 'pep').test_file()
        new_sid = process_peptides.runner(
            config['GLOBAL']['sid'],
            out_dir=out_dir,
            spc_cutoff=float(config['PREPROCESS'].get('spc_cutoff', 0.2)),
            top_n=int(config['PREPROCESS'].get('top_n', 2)),
            pf_score=float(config['PREPROCESS'].get('pf_score', 0.5)),
        )
    elif not os.path.isfile(new_sid):
        raise ValueError(f"-skip True with -is_pep True needs the protein tables of a previous run in {out_dir}")
    config['GLOBAL']['sid'] = new_sid


def preprocessing(infile, config):
    validate.InputTester(infile, 'in').test_file()
    generate_complexes.runner(
        infile=infile,
        db=config['GLOBAL']['db'],
        is_ppi=config['PREPROCESS']['is_ppi'],
        hypothesis=config['PREPROCESS']['merge'],
        mode=config['GLOBAL']['mode'],
        fr_nr=config['PREPROCESS']['all_fract'],
    )
    #  # sample specific folder
    tmp_folder = io.file2folder(infile, prefix=config['GLOBAL']['temp'])
    features_and_prediction.runner(
        base=tmp_folder,
        go_obo=config['GLOBAL']['go_obo'],
        tsp_go=config['GLOBAL']['sp_go'],
        model=config['GLOBAL']['rf']
    )
    return True


def run_from_gui(config_dict):
    """
    Run the main pipeline from the GUI with a specified configuration file.
    """
    config = configparser.ConfigParser()
    for section, params in config_dict.items():
        config[section] = {k: str(v) for k, v in params.items()}
    # the GUI has no mode selector yet; ppi mode is CLI-only
    if 'mode' not in config['GLOBAL']:
        config['GLOBAL']['mode'] = 'complex'
    validate.InputTester(config['GLOBAL']['db'], 'db').test_file()
    validate.InputTester(config['GLOBAL']['sid'], 'ids').test_file()
    check_options(config)
    peptide_input(config)
    files = pd.read_csv(config['GLOBAL']['sid'], sep='\t')
    files = [os.path.abspath(x) for x in files['Sample']]

    if config['GLOBAL']['skip'] == 'False':
        for infile in files:
            preprocessing(infile, config)

    collapse.runner(
        tmp_=config['GLOBAL']['temp'],
        ids=config['GLOBAL']['sid'],
        cal=config['GLOBAL']['cal'],
        mw=config['GLOBAL']['mw'],
        fdr=config['POSTPROCESS']['fdr'],
        collapse_mode=config['POSTPROCESS']['collapse_mode'],
        mrg=config['PREPROCESS']['merge'],
        pipeline_mode=config['GLOBAL']['mode'],
    )
    combined_file = os.path.join(config['GLOBAL']['temp'], 'combined.txt')
    differential.runner(
        infile=combined_file,
        sample_ids=config['GLOBAL']['sid'],
        outf=config['GLOBAL']['output'],
        temp=config['GLOBAL']['temp'],
        dif=config['GLOBAL']['diff'],
        mode=config['GLOBAL']['mode']
    )


def main():
    config = create_config()

    ## add logging
    log_out = f"log_{datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}.log"
    log_file = open(log_out, "w")
    sys.stdout = Tee(sys.__stdout__, log_file)
    sys.stderr = Tee(sys.__stderr__, log_file)

    validate.InputTester(config['GLOBAL']['db'], 'db').test_file()
    validate.InputTester(config['GLOBAL']['sid'], 'ids').test_file()
    check_options(config)
    peptide_input(config)

    files = pd.read_csv(config['GLOBAL']['sid'], sep='\t')
    files = [os.path.abspath(x) for x in files['Sample']]

    if config['GLOBAL']['skip'] == 'False':
        for infile in files:
            preprocessing(infile, config)
    
    collapse.runner(
        tmp_=config['GLOBAL']['temp'],
        ids=config['GLOBAL']['sid'],
        cal=config['GLOBAL']['cal'],
        mw=config['GLOBAL']['mw'],
        fdr=config['POSTPROCESS']['fdr'],
        collapse_mode=config['POSTPROCESS']['collapse_mode'],
        mrg=config['PREPROCESS']['merge'],
        pipeline_mode=config['GLOBAL']['mode'],
    )
    combined_file = os.path.join(config['GLOBAL']['temp'], 'combined.txt')
    differential.runner(
        combined_file,
        config['GLOBAL']['sid'],
        config['GLOBAL']['output'],
        config['GLOBAL']['temp'],
        config['GLOBAL']['diff'],
        config['GLOBAL']['mode'],
    )

if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        pass
