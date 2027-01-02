"""
This is a demo script for comparing GMMs using the trellis plots, response
spectra, hierarchical clustering plots, Euclidean distance matrix plots and
Sammons Maps plotting functions available within the SMT's comparison module.
"""
import os
import shutil

from openquake.smt.comparison import compare_gmpes as comp
from openquake.smt.comparison.utils_gmpes import (reformat_att_curves,
                                                  reformat_spectra)

import warnings
warnings.filterwarnings("ignore")


BASE = os.path.dirname(os.path.abspath(__file__))

# Inputs
INPUT = os.path.join(BASE, 'demo_input_files', 'demo_comparison.toml')

# Out dir
OUT = os.path.join(BASE, 'outputs_demo_comparison')


def run_comparison(file, out_dir):
    """
    Run the GMM comparison for the provided toml and return a dictionary
    storing the attenuation curves and a dictionary storing the spectra.

    The att_curves variable stores the attenuation curves for each
    imt-mag-depth combo per gmpe for the given input scenario.

    The user can examine the keys of each dictionary to better
    understand the additional information stored within.
    """
    # Generate plots and retrieve attenuation curve data from config object
    att_curves = comp.plot_trellis(file, out_dir)
    spectra = comp.plot_spectra(file, out_dir)
    comp.plot_ratios(file, out_dir)
    comp.plot_cluster(file, out_dir)
    comp.plot_sammons(file, out_dir)
    comp.plot_matrix(file, out_dir)

    return att_curves, spectra


def main(input_toml=INPUT, out_dir=OUT):
    """
    Run the demo GMM comparison workflow.
    """
    # Print that the analysis has started
    print("Starting GMM comparison analysis...")

    # Make a new directory for outputs
    if os.path.exists(out_dir):
        shutil.rmtree(out_dir)
    os.makedirs(out_dir)

    # Generate the GMM comparison plots
    att_curves, spectra = run_comparison(input_toml, out_dir)

    # Reformat the att_curves dictionary into a csv
    reformat_att_curves(
        att_curves, os.path.join(out_dir, 'attenuation_curves.csv'))

    # Reformat the spectra dictionary into a csv too
    reformat_spectra(
        spectra, os.path.join(out_dir, 'spectra.csv'))

    # Print that the analysis has finished
    print("GMM comparison analysis has successfully finished")


if __name__ == '__main__':
    main()
