Strong-Motion Tools (smt) module
################################

The :index:`Strong-Motion Tools` module contains capabilities for (1) computation, plotting and distillation of ground-motion residual distributions (including single station residual analysis and statistical scoring metrics) and (2) comparison of GMPE behaviours for highly-customisable ground-shaking scenarios (which importantly, consider the finiteness of ruptures rather than using point sources).

A set of demo analyses with complete inputs and scripts for utilising the capabilities documented here are available within ``oq-mbtk\openquake\smt\demos``.

Please note that this documentation assumes an elementary knowledge of ground-motion modelling/characterisation and residual analysis. Therefore, this documentation's purpose is to facilitate the application of the smt by a user who is already familiar with the underlying theory. References are provided throughout.

Performing a Residual Analysis
*********************************************
The smt provides capabilities (parsers) for converting a provided dataset into a ground-motion database that can be subsequently used in a residual analysis.

The inputted dataset usually comprises of a ground-motion record flatfile. Many seismological institutions provide flatfiles of processed ground-motion records. These flatfiles often slightly differ in format, but generally follow a template of a CSV file in which each row represents a single ground-motion record, that is, a recording of the observed ground-motion at a single station. Each record contains information for (1) the associated earthquake (e.g. moment magnitude, hypocentral location, focal depth), (2) the associated site parameters (e.g. shear-wave velocity in the upper 30m of a site (Vs30)) and (3) ground-motion intensity values for various intensity measures (e.g. peak-ground acceleration (PGA), peak-ground velocity (PGV), spectral acceleration (SA) for various spectral ordinates). 

Within a residual analysis, the information provided in each ground-motion record is used to evaluate how closely a selection of GMPEs predict the observed ground-motion. The ground-motion records within a flatfile considered in a residual analysis will usually consist of earthquakes from the same region and of the same tectonic region type. 

When computing the expected ground-motions by each GMPE, the SMT leverages the OpenQuake Engine's capabilities to construct a finite rupture for each event from the available information for each earthquake, from which the distance types required for each GMPE (e.g. rjb, rrup) can be computed relative to each site (i.e. station) in the flatfile if missing for the given record. NOTE: The distance metrics in the flatfile will inherently be the result of a different finite rupture from that modelled within OpenQuake Engine for distance metric computation - if the user requires complete consistency between the considered distance metrics, the user can just remove all distance metrics provided within the inputted flatfile to ensure all of the metrics are computed using OpenQuake Engine instead.

Parsers are provided in the smt for the flatfiles of the ESM web service (``ESMFlatfileParserURL``), the ESM 2018 flatfile (``ESMFlatfileParser``), the NGA-West2 flatfiles (``NGAWest2FlatfileParser``, which requires both the RotD50 and the vertical flatfile) and the GEM flatfile (``GEMFlatfileParser``). The parsers can be found in ``oq-mbtk\openquake\smt\residuals\parsers``. The smt does not process time histories, and therefore the flatfile must contain the intensity measure values.

The rows of a flatfile with missing or invalid metadata (e.g. no magnitude or Vs30) are skipped by the parsers. This only raises a warning, which provides the number of skipped rows and the reasons for the first five of them. The NGA-West2 parser also prints the number of records it removes beforehand because of missing values, and uses the most common name of each earthquake and the most common owner of each station (some of them have several in the flatfile). An error is raised if all of the rows are invalid.

An error is also raised if the flatfile contains duplicate records, i.e. valid rows with the same event, network and station codes (and location code for the ESM flatfiles). For example, ESM can provide a record once for each fault segment of an event. The duplicates must be removed from the flatfile before it is parsed.

Values of -999 are considered to be missing. Some of the values in the GEM flatfile are followed by a note in brackets (e.g. if an intensity measure could not be converted to RotD50). These values are used, and the notes are ignored.

In this example, we will consider the parser for flatfiles downloaded from the ESM (Engineering Strong-Motion database) flatfile web service (https://esm-db.eu/esmws/flatfile/1/) for the parsing of a subset of the ESM comprising of active shallow crustal earthquakes from Albania and the surrounding regions. The ``ESMFlatfileParser`` (found in ``oq-mbtk\openquake\smt\residuals\parsers\esm_flatfile_parser.py``) should be used instead for the ESM 2018 flatfile, which has different columns. The example residual analysis considered here consequently focuses on identifying the most appropriate GMPEs for predicting ground-motions generated from active shallow crustal earthquakes in Albania.
   
Parsing a Ground-Motion Flatfile into a Database
************************************************

Herein we provide a brief description of the various steps for the parsing of the example ESM flatfile. Note that we use the symbol ``>`` as the prompt in a terminal throughout the smt documentation, hence every time you find some code starting with this symbol this indicates a command you must type in your terminal. 

1. First we must import the ``ESMFlatfileParserURL`` and the required python modules for managing the output directories:
    
    .. code-block:: ini
    
        > # Import required python modules
        > import os
        > import shutil
        > from openquake.smt.residuals.parsers.esm_url_flatfile_parser import ESMFlatfileParserURL

2. Next we need to specify the base path, the flatfile path and the database output location:

    .. code-block:: ini
    
        > # Specify base path (here the folder of the demo inputs)
        > DATA = os.path.join('openquake', 'smt', 'demos', 'demo_input_files')
        >
        > # Specify flatfile paths
        > flatfile = os.path.join(DATA, 'demo_flatfile.csv')
        >
        > # Specify database output location
        > database = os.path.join(DATA, 'database')
        >
        > # If the database already exists first remove
        > if os.path.exists(database):
        >     shutil.rmtree(database)

3. Now we can parse the flatfile into a database using the ``ESMFlatfileParserURL`` with the autobuild class method:

    .. code-block:: ini
    
        > # Specify database ID and database name:
        > DB_ID='000'
        > DB_NAME='ESM_Albania'
        >
        > # Parse flatfile
        > parser = ESMFlatfileParserURL.autobuild(DB_ID, DB_NAME, database, flatfile)

4. The flatfile will now be parsed by the ``ESMFlatfileParserURL``, and the parsed ground-motion database will be outputted as a single pickle (``.pkl``) file in the specified output location. This file contains both the metadata and the intensity measures of each record. We can now use this database to perform a GMPE residual analysis. Note that the flatfile should be parsed again if the smt is updated, because a database saved with an earlier version may not be compatible.

Computing the Ground-Motion Residuals
*************************************

Following the parsing of a flatfile into a pickled ground-motion database object, we can now specify the inputs for the performing of a residual analysis. Residual analysis compares the observed and expected (i.e. predicted) ground-motion for a combination of source, site and path parameters to evaluate the performance of GMPEs. Residuals are computed using the mixed effects methodology of Abrahamson and Youngs (1992), in which the total residual is split into an inter-event component and an intra-event component. Abrahamson and Youngs (1992) should be consulted for a detailed overview of ground-motion residuals.

We can specify the inputs to perform a residual analysis as follows:

1. We can specify the GMPEs we want to evaluate, and the intensity measures we want to evaluate each GMPE for as a ``gmpe_list`` and an ``imt_list`` within lists:

    .. code-block:: ini
    
        > # Specify some GMPEs and intensity measures within a list
        > gmpe_list = ['AbrahamsonEtAl2014',
        >              'BooreEtAl2020',
        >              'KothaEtAl2020',
        >              'LanzanoEtAl2019_RJB_OMO']
        > imt_list = ['PGA', 'SA(0.2)', 'SA(0.6)', 'SA(1.0)']
        
2. We can also specify the GMPEs and intensity measures within a ``.toml`` file. The ``.toml`` file method permits easier specification of additional parameters accepted by some GMMs compared to when specifying them in lists of strings as demonstrated above.

   The additional input parameters which are specifiable for certain GMPEs are available within their corresponding GMPE modules (the ``.py`` GMM files found in ``oq-engine\openquake\hazardlib\gsim``). Note that ModifiableGMPE cannot be used within a residual analysis (an error is raised), but it can be used within the Comparison module.
   
   The ``.toml`` file for specifying GMPEs and intensity measures to consider within a residual analysis should be specified as follows:
   
    .. code-block:: ini
    
       [models.AbrahamsonEtAl2014]
        
       [models.BooreEtAl2020]
        
       [models.KothaEtAl2020]
       
       [models.LanzanoEtAl2019_RJB_OMO]
    
       # Examples below of how some GMPEs not considered in this residual analysis
       # with additional parameters can be specified within the toml
    
       [models.AbrahamsonGulerce2020SInter]
       region = "CAS" # String representation in a list of GMMs would be "[AbrahamsonGulerce2020SInter]\nregion='CAS'"     
       
       [models.NGAEastUSGSGMPE]
       gmpe_table='nga_east_Frankel.hdf5'
            
       [imts]
       imt_list = ['PGA', 'SA(0.2)', 'SA(0.6)', 'SA(1.0)']    
          
3. Following specification of the GMPEs and intensity measures, we can now compute the ground-motion residuals using the Residuals module's capabilities.

   We first need to load the database from the ``.pkl`` file (stored within the database folder):

    .. code-block:: ini
       
       > # Import more required python modules
       > import pickle
       > import openquake.smt.residuals.gmpe_residuals as res
       > import openquake.smt.residuals.residual_plotter as rspl
       >   
       > # Create path to the file of the parsed database
       > database_file = os.path.join(database, 'database.pkl')
       >
       > # Load the database
       > sm_database = pickle.load(open(database_file, "rb"))
       >
       > # If the output folder already exists delete, then create output folder
       > out_folder = os.path.join(DATA, 'residuals')
       > if os.path.exists(out_folder):
       >    shutil.rmtree(out_folder)
       > os.mkdir(out_folder)

4. Now we compute the residuals using the specified GMPEs (normalising by each GMPE's sigma) and intensity measures for the database we have parsed from the flatfile:

   Note that here ``resid`` is the residuals object which stores (1) the observed ground-motions and associated metadata from the parsed flatfile, (2) the corresponding predicted ground-motion per GMPE and (3) the computed residual components per GMPE per intensity measure. The residuals object also stores the GMPEs (``resid.gmpe_list``) and the intensity measures (``resid.imts``), including if these inputs are specified within a ``.toml`` file.

    .. code-block:: ini
       
       > # Compute residuals using GMPEs and intensity measures specified in lists
       > comp = 'Geometric' # Use the geometric mean of H1 and H2 as the observed values to compare against the GMPE predictions
       > resid = res.Residuals(gmpe_list, imt_list)
       > resid.compute_residuals(sm_database, component=comp) # can also be set to 'rotD50', 'rotD00', 'rotD100', or to an as-recorded component ('U', 'V' or 'W')
       >
       > # The residuals are normalised by default, but they can also be computed in ln units
       > resid.compute_residuals(sm_database, component=comp, normalise=False)
       >
       > # The first nodal plane of each event is used by default. This can be changed to an idealised dip and rake based on
       > # the mechanism type of each event (0), or to the second nodal plane (2) if it is available for all of the events
       > resid.compute_residuals(sm_database, nodal_plane_index=0, component=comp)
       >
       > # SA values beyond the longest usable period of their record are left out by default (with a warning stating how
       > # many per intensity measure). Records without a longest usable period are kept. The longest usable period of the
       > # vertical component is used for 'W' (or that of the horizontals if missing). All of the values can be used with
       > resid.compute_residuals(sm_database, component=comp, usable_periods_only=False)
       >
       > # OR compute residuals using GMPEs and intensity measures specified in .toml file
       > resid = res.Residuals.from_toml(toml_fname)
       > resid.compute_residuals(sm_database)
       >
       > # OR compute residuals using GMPEs specified in a GMC XML and intensity measures specified in a list
       > resid = res.Residuals.from_xml(xml_fname, imt_list)
       >
       > # We can export the residuals, observations, predicted medians and sigmas to a text file (which
       > # states if the residuals are normalised or in ln units)
       > resid.export_residuals(txt_fname)
       >
       > # And we can pickle the residuals too
       > resid.pickle_residuals(pkl_fname)

   The following should be considered when computing the residuals:

   * Observations which are missing or equal to zero for an intensity measure are not used for it, because the residuals are computed from the ln of the observations.
   * A warning is raised if a GMPE requires a parameter which is missing for some or all of the records. An error is raised if the GMPE cannot provide a prediction because of this.
   * An error is raised if an intensity measure is outside of the period range of a GMPE. If the coefficients of a GMPE are not stored in a coefficients table then its period range is not checked (a warning is raised).

Plotting of Residuals
*********************

1. Now we have computed the residuals, we can generate various basic plots describing the residual distribution.

   We can generate probability density function plots of the total, inter-event and intra-event residuals to compare the residual distributions to those expected for a GMPE which exactly represents the observations. The residuals are labelled as ``Z`` if they are normalised by each GMPE's sigma, and as ``Residual`` in ln units if they are not (the expected distribution is only plotted for normalised residuals).

   The expected distribution has a mean of zero. Its standard deviation is 1 for the total residuals (i.e. the standard normal distribution), but is below 1 for the inter-event and intra-event residuals if events have few records. This is because the method of Abrahamson and Youngs (1992) pulls the inter-event residual of an event towards zero if it has few records. The expected standard deviations are computed from the number of records per event and the inter-event and intra-event sigma of the GMPE, and are given in the legend of each plot.

   Probability density function plots can be generated as follows. In all of the plotting functions ``gmpe`` must be a key of ``resid.gmpe_list`` (e.g. ``'BooreEtAl2020'`` if the GMPEs are specified in a list, or ``'[BooreEtAl2020]'`` if they are specified in a ``.toml`` file) and ``imt`` must be one of ``resid.imts``:

    .. code-block:: ini
       
       > # Make residual pdf plot for given gmpe and imt
       > rspl.ResidualPlot(resid, gmpe, imt, fname)

Residual distribution plot for Boore et al. 2020 and PGA:
    .. image:: /contents/smt_images/residual_histogram_PGA.png
    
2. We can also plot the means and standard deviations of the distributions of the residuals over all considered periods at once (the plot titles state if the residuals are normalised by each GMPE's sigma or in ln units). For normalised residuals, the dashed lines in the standard deviation plots are the values expected for a GMPE which exactly represents the observations. This is 1 for the total residuals, and is plotted for each GMPE (in the same colour as its markers) for the inter-event and intra-event residuals:
   
    .. code-block:: ini
       
       > # Plot means and stddevs of all GMPEs residual distributions w.r.t. period:
       > rspl.plot_residual_means_and_stds_with_period(resid, fname)
       >
       > # Generate CSV of this information (the first cell states if the residuals are normalised or in ln units)
       > rspl.residual_means_and_stds_table(resid, fname) 

Plot of residual distributions versus spectral acceleration: 
    .. image:: /contents/smt_images/means_and_stds_vs_period.png

3. Plots for residual trends (again for total, inter-event and intra-event components) with respect to explanatory variables (magnitude, focal depth, distance and vs30) can also be generated in a similar manner (the residuals are labelled in the same way). Here we will demonstrate for distance and magnitude:
   
    .. code-block:: ini
       
       > # Plot the total and intra-event residuals w.r.t. rrup distance (the distance_type can also be 'rjb', 'rx', 'repi'
       > # etc, and plot_type='log' gives a log distance axis, which is not possible for 'rx' because it can be negative)
       > rspl.ResidualWithDistance(resid, gmpe, imt, fname, distance_type="rrup")
       
    Residuals w.r.t. rrup for Boore et al. 2020 and PGA:
        .. image:: /contents/smt_images/residual_wrt_dist_PGA.png
  
    .. code-block:: ini
       
       > # Plot each component of residuals w.r.t. magnitude
       > rspl.ResidualWithMagnitude(resid, gmpe, imt, fname)

    Residuals w.r.t. magnitude for Boore et al. 2020 and PGA:
        .. image:: /contents/smt_images/residual_wrt_mag_PGA.png

GMPE Performance Ranking Metrics
********************************

    The smt contains implementations of several published GMPE ranking methodologies, which allow additional inferences to be drawn from the computed residual distributions. Brief summaries of each ranking metric are provided here, but the corresponding publications should be consulted for more information.

    
The Loglikelihood Method (Scherbaum et al. 2009)
================================================

   The loglikelihood method is used to assess information loss between GMPEs compared to the unknown "true" model. The comparison of information loss per GMPE compared to this true model is represented by the corresponding ground-motion residuals. A GMPE with a lower LLH value provides a better fit to the observed ground-motions (less information loss occurs when using the GMPE). It should be noted that LLH is a comparative measure (i.e. the LLH values have no physical meaning), and therefore LLH is only of use to evaluate two or more GMPEs.

   LLH values per GMPE aggregated over all (specified) intensity measures, LLH-based model weights and LLH per intensity measure can be computed as follows (the normalised residuals are always used for LLH, including if the residuals were computed in ln units):

    .. code-block:: ini
    
       > # Get LLH values for given GMPEs and intensity measures (gets LLH per IMT and also aggregated over IMTs)
       > resid.get_llh_values()
       >
       > # Generate a CSV table of LLH values per GMPE and per IMT
       > rspl.llh_table(resid, fname)
       >
       > # Generate a CSV table of LLH-based model weights for a GMPE logic tree
       > rspl.llh_weights(resid, fname)   
       >
       > # Plot LLH values per GMPE vs IMT
       > rspl.plot_llh_with_period(resid, fname)
       >
       > # Write GMC XML which uses weights based on LLH
       > resid.export_gmc_xml("LLH", fname)

    Loglikelihood versus period plot for considered GMPEs:
       .. image:: /contents/smt_images/llh_vs_period.png

Euclidean Distance Based Ranking (Kale and Akkar, 2013)
=======================================================

   The Euclidean distance based ranking (EDR) method considers the probability that the absolute difference between an observed ground-motion and a predicted ground-motion is less than a specific estimate, and is repeated over a discrete set of such estimates (one set per observed ground-motion per GMPE per the specified intensity measure). The total occurrence probability for such a set is the modified Euclidean distance (MDE). The corresponding EDR value is computed by summing the squares of the MDE (one per observation), normalising by the number of observations, introducing an additional parameter (Kappa) and then taking the square root. Kappa is used to penalise models displaying a larger predictive bias (here kappa is equal to the ratio of the Euclidean distance between obs. and pred. median ground-motion to the Euclidean distance between the obs. and pred. median ground-motion corrected by a predictive model derived from a linear regression of the observed data - the parameter sqrt(kappa) therefore provides the performance of the median prediction per GMPE).

   EDR score, the root mean square of the modified Euclidean distances (MDE Norm) and sqrt(k) (k is used henceforth to represent the median predicted ground-motion correction factor "Kappa" within the original methodology) per GMPE aggregated over all considered intensity measures, or per intensity measure can be computed as follows:
   
    .. code-block:: ini
    
       > # Get EDR, MDE Norm and sqrt(k) per GMPE aggregated over all IMTs
       > resid.get_edr_values()
       >
       > # Get EDR, MDE Norm and sqrt(k) per GMPE per IMT
       > resid.get_edr_wrt_imt()
       >
       > # Generate a CSV table of EDR values per GMPE and per IMT
       > rspl.edr_table(resid, fname)
       >
       > # Generate a CSV table of EDR-based model weights for a GMPE logic tree
       > rspl.edr_weights(resid, fname)   
       >
       > # Plot EDR score, MDE norm and sqrt(k) vs IMT
       > rspl.plot_edr_with_period(resid, fname)
       >
       > # Write GMC XML which uses weights based on EDR
       > resid.export_gmc_xml("EDR", fname)


    EDR versus period plot for considered GMPEs:
       .. image:: /contents/smt_images/edr_vs_period_value.png
       
    EDR median correction factor (sqrt(k)) versus period for considered GMPEs:
       .. image:: /contents/smt_images/edr_vs_period_kappa.png 
       
    MDE Norm versus period for considered GMPEs:
       .. image:: /contents/smt_images/edr_vs_period_MDE.png     

Stochastic Area Based Ranking (Sunny et al. 2021)
=======================================================

   The stochastic area ranking metric is the integral of the absolute difference between the cumulative distribution function of the GMPE and the empirical distribution function of the observations. A smaller value is representative of a better fit between the GMPE and the observed ground-motions.

    .. code-block:: ini
    
       > # Get stochastic area metric per GMPE and per IMT
       > resid.get_sto_wrt_imt()
       >
       > # Generate a CSV table of stochastic area values per GMPE and per IMT
       > rspl.sto_table(resid, fname)
       >
       > # Generate a CSV table of stochastic area-based model weights for a GMPE logic tree
       > rspl.sto_weights(resid, fname)   
       >
       > # Plot stochastic area vs IMT
       > rspl.plot_sto_with_period(resid, fname)
       >
       > # Write GMC XML which uses weights based on stochastic area
       > resid.export_gmc_xml("STO", fname)

    Stochastic area versus period plot for considered GMPEs:
       .. image:: /contents/smt_images/sto_vs_period.png

Single Station Residual Analysis
********************************

1. The smt's residuals module also offers capabilities for performing single station residual analysis (SSA).

   We can first specify a threshold for the minimum number of records each site must have to be considered in the SSA:
   
    .. code-block:: ini
    
       > # Specify threshold for min. num. records
       > threshold = 20
       >
       > # Get the sites meeting threshold (for same parsed database as above!)
       > top_sites = sm_database.rank_sites_by_record_count(threshold)
       
2. Following selection of sites using a threshold value, we can perform the SSA. For more details on the components of intra-event residuals considered in single-station residual analysis please consult Rodriguez-Marek et al. (2011), which is referenced repeatedly throughout the following section.

   We can compute the intra-event residual per record associated with the selected sites :math:`\delta W_{es}`, the average intra-event residual per site :math:`\delta S2S_S` and a residual variability :math:`\delta WS_{es}` (which is computed per record by subtracting the site-average intra-event residual from the intra-event residual of each recording at the station). The inter-event residuals are computed using the records of all of the stations which recorded the event, and not only those of the selected sites. An error is therefore also raised if a parameter required by a GMPE is missing for a station which is not selected, but recorded the same event as a selected one (the error provides the station). The events which none of the selected sites recorded are not used.
   The :math:`\delta S2S_S` term is characteristic of each site, and should (assuming the GMM perfectly predicts) equal 0 with a standard deviation of :math:`\phi_{S2S}`. A non-zero value for :math:`\delta S2S_S` is indicative of a bias in the prediction of the observed ground-motions at the considered site.
   
   NB: The standard deviation of the :math:`\delta WS_{es}` term (:math:`\phi_{SS}`) is the event-corrected single-station standard deviation of the GMPE. The single-station standard deviation also includes the inter-event standard deviation (:math:`\tau`), and is computed as :math:`\sigma_{SS} = \sqrt{\phi_{SS}^2 + \tau^2}` (equation 12 of Rodriguez-Marek et al., 2011). It can be used as a lower bound for the standard deviation in a PSHA which removes the ergodic assumption on site response.

   These site-specific components (:math:`\delta S2S_S`, :math:`\delta WS_{es}`, :math:`\phi_{S2S}` and :math:`\phi_{SS}`) are always computed in ln units, as in Rodriguez-Marek et al. (2011), so that they can be combined with the standard deviations of the GMPE.

   As previously, we can specify the GMPEs and intensity measures to compute the residuals per site for using either a GMPE list and intensity measure list, or from a ``.toml`` file.
    
    .. code-block:: ini
    
       > # Create SingleStationAnalysis object from gmpe_list and imt_list
       > ssa1 = res.SingleStationAnalysis(list(top_sites.keys()), gmpe_list, imt_list)
       >
       > # OR create SingleStationAnalysis object from .toml
       > ssa1 = res.SingleStationAnalysis.from_toml(list(top_sites.keys()), ssa_toml_fname)
       >
       > # Get the total, inter-event and intra-event residuals for each site
       > ssa1.get_site_residuals(sm_database) # Normalised by default, set normalise=False for ln units
       >
       > # As in compute_residuals, SA values beyond the longest usable period of their record are left out by default
       > ssa1.get_site_residuals(sm_database, usable_periods_only=False) # Use all of the values
       >
       > # The nodal plane of each event can also be changed as in compute_residuals
       > ssa1.get_site_residuals(sm_database, nodal_plane_index=0)
       >
       > # Get single station residual statistics (always in ln units) for each site and export to CSV
       > ssa1.station_residual_statistics(csv_output_fname)
      
3. We can plot the computed residual statistics as follows. The axis labels of the first plot state if the residuals are normalised or in ln units. The second plot is always in ln units:

    .. code-block:: ini
    
       > # First plot total, inter-event and intra-event residuals for each site
       > rspl.ResidualWithSite(ssa1, gmpe, imt, fname)
       >
       > # Then plot intra-event per site, average intra-event per site and residual variability per site
       > rspl.IntraEventResidualWithSite(ssa1, gmpe, imt, fname)

    Residuals per considered site for Boore et al. 2020 and PGA:
       .. image:: /contents/smt_images/[BooreEtAl2020]_PGA_AllResPerSite.png
        
    Intra-event residuals components per considered site for Boore et al. 2020 and PGA:
       .. image:: /contents/smt_images/[BooreEtAl2020]_PGA_IntraResCompPerSite.png

Comparing GMPEs
***************

1. Alongside the smt's capabilities for evaluating GMPEs in terms of residuals, we can also compare the behaviours of GMPEs for a given set of highly customisable earthquake scenarios using the tools within the Comparison module. The tools within the Comparison module includes plotting capabilities for response spectra and attenuation curves (trellis plots), as well as methods for considering the similarities of GMPE predictions in Euclidean space (i.e. distances) such as Sammon Maps and hierarchical clustering dendrogram plots. These tools are highly useful for better understanding the behaviours of GMMs in ground-shaking scenarios of interest to a specific region and tectonic region type. These scenarios could potentially be identified from a disaggregation analysis for some sites of interest within a PSHA. Therefore, such tools can be used to help further inform the construction of a GMC logic tree using some GMPEs identified as being potentially suitable for application to a given region and tectonic region type from a residual analysis.
    
    .. code-block:: ini
    
       > # Import GMPE comparison tools
       > from openquake.smt.comparison import compare_gmpes as comp

2. The inputs for these comparative tools must be specified within a single ``.toml`` file as provided below. GMPE parameters can be specified in the same way as within residual analysis input ``.toml`` file. To plot a GMPE logic tree we must assign model weights using ``lt_weight_gmc1`` or ``lt_weight_gmc2`` in each GMPE depending on which GMC logic tree we wish to include the GMPE within (any number of GMC logic trees can be plotted within one analysis, and they must be numbered from 1). A GMPE can be included in more than one logic tree, and is plotted if this is requested for at least one of them. To plot only the final logic tree and not the individual GMPEs comprising it, we use ``lt_weight_gmc1_plot_lt_only`` instead (depending on which GMC we wish to not plot the individual GMPEs for - see the ``.toml`` file below for an example of these potential configurations).

   GMPEs are defined in natural log (ln) units, so each logic tree is computed as the weighted mean of the ln of the predictions of its GMPEs. The exponential of this mean is then plotted and exported. The median plus sigma and median minus sigma curves are computed in the same way if ``Nstd`` is larger than 0. A logic tree is only computed for the intensity measures supported by all of its GMPEs. Macroseismic intensities (``MMI`` and ``JMA``) are an exception to the above, because the GMPEs do not provide them in ln units. The logic trees are therefore computed from the values themselves, which are plotted on linear axes.
   
   In the comparison module ``.toml`` file the user must specify the source parameters (here compressional thrust faulting, Mw 5 to Mw 7), site parameters (e.g. vs30), and some GMPEs to evaluate in the specified ground-shaking scenarios. All of the available options are within the example below and within the ``.toml`` file of the Comparison module demo (``openquake\smt\demos\demo_input_files\demo_comparison.toml``), in which the optional ones are set to their default values. The ``rup_file`` and ``gmc_xml`` keys are commented out within the demo because they replace ``source_properties`` and ``models``.

   The Comparison module leverages the OpenQuake Engine to construct a finite rupture from the provided source information in the ``.toml`` file, which ensures the distance metrics required for a given GMPE (e.g. rrup, rjb) are always available when computing the ground-motions in the given ground-shaking scenario. Some GMPEs also require site parameters which are not within the example below (e.g. ``siteclass``, ``soiltype`` or ``slope``). A warning is raised if one of them is missing, because OpenQuake then sets it to zero. If ``ztor`` is not specified and the rupture would extend above the surface for the given magnitude and depth, the rupture is moved down so that its top edge is at the surface. If a rupture is provided using the ``rup_file`` key then its magnitude and depth are used in all of the plots, including the Sammon Maps, dendrograms and matrix plots.
   
    .. code-block:: ini
    
        [general]
        imt_list = ['PGA', 'SA(0.2)', 'SA(1.0)'] # IMTs to compute attenuation curves for
        max_period = 2 # Max period for response spectra (a GMPE is only plotted up to its own max period)
        minR = 0 # Min dist. (of dist_type) used in trellis, ratio, Sammon's, clusters and matrix plots
        maxR = 300 # Max dist. of the sites from the rupture, and max dist. of the trellis and ratio plots
        dist_type='repi' # Distance metric of all of the plots ('repi', 'rrup', 'rjb' or 'rhypo')
        dist_list = [10, 100, 250] # Distance intervals for use in spectra plots
        Nstd = 0 # Number of sigma above and below the median to also plot (0 = median only)

        [site_properties] # Specify site properties (vs30 must be specified - the others are proxied if key is missing)
        vs30 = 800
        vs30measured = false # true if the vs30 is measured, or false if it is inferred (default if key is missing)
        z1pt0 = -999  # (m) - if -999 compute from each GMM's own vs30 to z1pt0 relationship
        z2pt5 = -999  # (km) - if -999 compute from each GMM's own vs30 to z2pt5 relationship
        z1pt4 = -999  # (m) - if -999 compute from the vs30 (only used by MorikawaFujiwara2013)
        up_or_down_dip = 1 # 1 = down-dip (hanging wall), 0 = up-dip (footwall)
        volc_back_arc = false # true or false
        eshm20_region = 0 # Residual attenuation cluster to use for KothaEtAl2020ESHM20
        # Any other OpenQuake site parameter which a GMPE requires can be added too e.g. siteclass = "C"

        [source_properties] # Characterise EQ as finite rupture (can omit if providing rupture in "rup_file" key)
        lon = 0 # Lon and lat values can be omitted (are set to zero if missing from the toml)
        lat = 0
        strike = 0
        dip = 45
        rake = 60 # Must be provided. Strike and dip can be approximated if set to -999
        mags = [5,6,7] # mags of the trellis, response spectra and ratio plots
        depths = [20,25,30] # depth per magnitude of the trellis, response spectra and ratio plots
        ztor = -999 # List with one ztor (km) per magnitude, or set to -999 to NOT consider
        aratio = 2 # If set to -999 the user-provided trt string will be used to assign a trt-dependent aratio
        trt = -999 # Either -999 to use provided aratio OR specify a trt string to assign a trt-dependent proxy

        [rup_file] # NOTE: Adding this key means an OQ rup is used instead of the info in "source_properties"
        fname = "rup.xml" # Can be an XML or CSV format OQ rupture.

        [euclidean_analysis] # Mags/depths for Sammons maps, matrix plots and clustering (can omit if unneeded)
        mag_spacing = 0.1
        mags_depths = [[5, 20], [6, 20], [7, 20]] # [[mag, depth], [mag, depth], [mag, depth]] 
        gmpe_labels = ['B20', 'L19', 'K1', 'K2', 'K3', 'K4', 'K5', 'CB14', 'AK14']

        [models] # Specify GMMs (not required if providing a GMC XML file in the "gmc_xml" key)
  
        # Plot logic tree and individual GMPEs for below GMC logic tree config (gmc1)
        [models.BooreEtAl2020]
        lt_weight_gmc1 = 0.3
         
        [models.LanzanoEtAl2019_RJB_OMO]
        lt_weight_gmc1 = 0.40

        # Default K20_ESHM20 logic tree branches considered in gmc1
        [models.1-KothaEtAl2020ESHM20]
        lt_weight_gmc1 = 0.000862
        sigma_mu_epsilon = 2.85697 
        c3_epsilon = 1.72    

        [models.2-KothaEtAl2020ESHM20]   
        lt_weight_gmc1 = 0.067767
        sigma_mu_epsilon = 1.35563
        c3_epsilon = 0

        [models.3-KothaEtAl2020ESHM20]
        lt_weight_gmc1 = 0.162742
        sigma_mu_epsilon = 0
        c3_epsilon = 0        

        [models.4-KothaEtAl2020ESHM20]
        lt_weight_gmc1 = 0.067767
        sigma_mu_epsilon = -1.35563
        c3_epsilon = 0 

        [models.5-KothaEtAl2020ESHM20]
        lt_weight_gmc1 = 0.000862
        sigma_mu_epsilon = -2.85697 
        c3_epsilon = -1.72    
            
        # Plot logic tree only for the second GMC logic tree config (gmc2)
        [models.CampbellBozorgnia2014]
        lt_weight_gmc2_plot_lt_only = 0.50
        estimate_ztor=true

        [models.AkkarEtAlRjb2014]
        lt_weight_gmc2_plot_lt_only = 0.50

        # Also specify a GMM to compute ratios of the attenuation against (GMM/baseline)
        [ratios_baseline_gmm.BooreEtAl2020]

        [gmc_xml] # NOTE: Adding this key means the GMMs in an XML are used instead of those in the "models" key
        fname = "gmc.xml" # Path to a regular OQ GMC XML which inherently has a weight per GMM
        trt = "Active Shallow Crust" # GMC LT to use from the provided XML (or set to "all" to use all LTs)
        plot_lt_only = false # If false plot the individual GMMs, if true then plot only the weighted mean LTs
        other_gmpes = ["[ChiouYoungs2014]\nregion='JPN'", "KothaEtAl2020ESHM20"] # Other GMMs to plot

        [custom_plotting]
        custom_colors_flag = false # Set to true for custom colours in plots
        custom_colors_list = ['lime', 'dodgerblue', 'gold', '0.8']
        custom_lt_labels = "{'lt_gmc_1': 'updated LT', 'lt_gmc_2': 'original LT'}" # Dict (as a string) of the label of each LT ("{}" = default labels)
            
3. Trellis Plots 

   We can generate trellis plots (predicted ground-motion by each considered GMPE versus distance) for different magnitudes and intensity measures (specified in the ``.toml`` file). GMPEs which do not support an intensity measure are left out of its plots, and an error is raised if none of the GMPEs support it. A few GMPEs provide values for intensity measures which they are not defined for, in which case a warning is raised.
   
   The attenuation curves and response spectra for a given run configuration can be exported into CSVs as demonstrated within the Comparison module demo (``openquake\smt\demos\demo_comparison.py``).

    .. code-block:: ini
       
       > # Generate trellis plots 
       > comp.plot_trellis(comp_toml, output_directory)

    Trellis plots for input parameters specified in toml file:
       .. image:: /contents/smt_images/TrellisPlots.png
   
   The user can also automatically plot observations from a ground-motion flatfile against the GMPE attenuation curves by specifying an optional argument of ``obs_data_fname``, which must be the path to a CSV file
   containing a GEM-format ground-motion flatfile. An example of the GEM flatfile format can be found within ``openquake\smt\tests\comparison\data\inputs\gem_flatfile_sample.csv``.

4. Spectra Plots

   We can also plot response spectra:

    .. code-block:: ini
    
       > # Generate spectra plots
       > comp.plot_spectra(comp_toml, output_directory) 

    Response spectra plots for input parameters specified in toml file:
        .. image:: /contents/smt_images/ResponseSpectra.png

   Similarly to within the trellis plotting, the user can also automatically plot observations (spectra) from a ground-motion flatfile against the GMPE response spectra by specifying an optional argument of ``obs_data_fname``, which represents the path to a CSV file
   containing a GEM-format ground-motion flatfile.

5. Plot of Spectra from a Record

   The spectra of a processed record can also be plotted along with predictions by the selected GMPEs for the same ground-shaking scenario. Only 1 magnitude, 1 depth and 1 distance can be specified in the ``.toml`` file in this case. An example of the input files for this capability using a record of the 1999 Chamoli earthquake can be found in the test files for the
   Comparison module (``oq-mbtk\openquake\smt\tests\comparison\data\inputs``). A comparison of a record's spectra against some GMPEs can be generated as follows:

    .. code-block:: ini
    
       > # Generate plot of observed spectra and predictions by GMPEs
       > comp.plot_spectra(comp_toml, output_directory, obs_spectra_fname='Chamoli_1999_03_28_EQ_UKHI_rec.csv') 

    Response spectra plots for input parameters specified in toml file:
        .. image:: /contents/smt_images/ResponseSpectra_Chamoli_1999_03_28_19_05_11_recorded_at_UKHI.png      

6. Plot of ratios of attenuation curves

   The ratios of the median predictions from each GMPE and a baseline GMPE (specified in the ``.toml`` file - see above) can also be plotted. It should be noted that ratios are not computed/plotted for any specified GMC logic trees, or for the GMPEs for which only the logic tree is plotted (i.e. those with a ``plot_lt_only`` weight). The baseline GMPE can also be specified if the GMPEs are taken from a GMC XML, and it must support all of the intensity measures. An example is provided in the demo files:

    .. code-block:: ini
    
       > # Plot ratios of median attenuation curves for each individual GMPE/median attenuation curves for baseline GMPE
       > comp.plot_ratios(comp_toml, output_directory) 

    Ratio plots for input parameters specified in toml file (note that here the baseline GMPE is ``BooreEtAl2020``):
        .. image:: /contents/smt_images/RatioPlots.png      

7. Sammon Maps

   We can plot Sammon Maps to examine how similar the medians (and 16th and 84th percentiles) of predicted ground-motion of each GMPE are (see Sammon, 1969 and Scherbaum et al. 2010 for more details on the Sammon Mapping procedure).

   The Sammon Maps, dendrograms and matrix plots all use the Euclidean distances between the ln of the ground-motions predicted by each GMPE for the magnitudes and distances specified in the ``.toml`` file. A given ratio between the predictions of two GMPEs therefore has the same effect at all magnitudes and distances. GMPEs and logic trees which do not support an intensity measure are left out of the plots for it.
   
   A larger distance between two plotted GMPEs represents a greater difference in the predicted ground-motion. It should be noted that: (1) more than one 2D configuration can exist for a given set of GMPEs and (2) that the absolute numbers on the axes do not have a physical meaning.
  
   Sammon Maps can be generated as follows:
   
    .. code-block:: ini
    
       > # Generate Sammon Maps
       > comp.plot_sammons(comp_toml, output_directory)   

    Sammon Maps (median predicted ground-motion) for input parameters specified in toml file:
       .. image:: /contents/smt_images/Median_SammonMaps.png
    
8. Hierarchical Clustering

   Dendrograms can be plotted as an alternative tool to evaluate how similarly the predicted ground-motion is by each GMPE.
   
   Within the dendrograms the GMPEs are clustered hierarchically (i.e. the GMPEs which are clustered together at shorter Euclidean distances are more similar than those clustered together at larger Euclidean distances).
  
   Hierarchical clustering plots can be generated as follows:

    .. code-block:: ini
       
       > # Generate dendrograms
       > comp.plot_cluster(comp_toml, output_directory)

    Dendrograms (median predicted ground-motion) for input parameters specified in toml file:
       .. image:: /contents/smt_images/Median_Clustering.png
         
9. Matrix Plots of Euclidean Distance

   In addition to Sammon Maps and hierarchical clustering, we can also plot the Euclidean distance (in ln units) between the predicted ground-motions by each GMPE in a matrix plot.
   
   Within the matrix plots the darker cells represent a smaller Euclidean distance (and therefore greater similarity) between each GMPE for the given intensity measure.
   
   Matrix plots of Euclidean distance can be generated as follows:   

    .. code-block:: ini
    
       > # Generate matrix plots of Euclidean distance
       > comp.plot_matrix(comp_toml, output_directory)

    Matrix plots of Euclidean distance between GMPEs (median predicted ground-motion) for input parameters specified in toml file:
       .. image:: /contents/smt_images/Median_Euclidean.png
    
10. Using ModifiableGMPE to modify GMPEs within an SMT Comparison ``.toml``. 

    In addition to specifying predefined arguments for each GMPE, the user can also modify GMPEs using ModifiableGMPE (found in ``oq-engine\openquake\hazardlib\gsim\mgmpe\modifiable_gmpe.py``).
   
    Using the capabilities of this GMPE class we can modify GMPEs in various ways, including scaling the median and/or sigma by either a scalar or a vector (different scalar per IMT), set a fixed total GMPE sigma, partition the GMPE sigma using a ratio and using a different sigma model or site amplification model than those provided by a GMPE by default. A vector must contain each of the intensity measures which are considered (including the periods of the response spectra), because the GMPE is otherwise left out of the plots for the missing ones. If several modifications are specified for a GMPE then they are applied in the order in which they are listed in the ``.toml`` file.

    Some examples of how the ModifiableGMPE can be used within the comparison module input ``.toml`` when specifying GMPEs are provided below. Note that ModifiableGMPE is not supported within a residual analysis (an error is raised):
   
    .. code-block:: ini

        [models]

        [models.0-ModifiableGMPE]
        gmpe = "YenierAtkinson2015BSSA"
        sigma_model = "al_atik_2015_sigma" # Use Al Atik (2015) sigma model

        [models.1-ModifiableGMPE]
        gmpe = "CampbellBozorgnia2014"
        fix_total_sigma = "{'PGA': 0.750, 'SA(0.1)': 0.800, 'SA(0.5)': 0.850}" # Set total sigma per imt

        [models.2-ModifiableGMPE]
        gmpe = "CampbellBozorgnia2014"
        with_betw_ratio = 1.7 # Add between-event and within-event sigma using ratio of 1.7 to partition total sigma
               
        [models.3-ModifiableGMPE]
        gmpe = "CampbellBozorgnia2014"
        set_between_epsilon = 1.5 # Set between-event epsilon (i.e. tau epsilon)
                                 
        [models.4-ModifiableGMPE]
        gmpe = "AbrahamsonEtAl2014"
        median_scaling_scalar = 1.4 # Scale median by factor of 1.4 over all imts

        [models.5-ModifiableGMPE]
        gmpe = "AbrahamsonEtAl2014"
        median_scaling_vector = "{'PGA': 1.10, 'SA(0.1)': 1.15, 'SA(0.5)': 1.20}" # Scale median by imt-dependent factor

        [models.6-ModifiableGMPE]
        gmpe = "KothaEtAl2020"
        sigma_scaling_scalar = 1.05 # Scale sigma by factor of 1.05 over all imts

        [models.7-ModifiableGMPE]
        gmpe = "KothaEtAl2020"
        sigma_scaling_vector = "{'PGA': 1.20, 'SA(0.1)': 1.15, 'SA(0.5)': 1.10}" # Scale sigma by imt-dependent factor

        [models.8-ModifiableGMPE]
        gmpe = "BooreEtAl2014"
        site_term = 'CY14SiteTerm' # Use CY14 site term

        [models.9-ModifiableGMPE]
        gmpe = "AtkinsonMacias2009"
        site_term = "BA08SiteTerm" # Use BA08 site term

        [models.10-ModifiableGMPE]
        gmpe = "AtkinsonMacias2009"
        site_term = "BSSA14SiteTerm" # Use BSSA14 site term

        [models.11-ModifiableGMPE]
        gmpe = "BooreEtAl2014"
        site_term = "NRCan15SiteTerm" # Use NRCan15 site term ("base" kind)

        [models.12-ModifiableGMPE]
        gmpe = "BooreEtAl2014"
        site_term = "NRCan15SiteTermLinear" # Use NRCan15 site term ("linear" kind)

        [models.13-ModifiableGMPE]
        gmpe = "AtkinsonBoore2006Modified2011"
        site_term = "CEUS2020SiteTerm_refVs30=760" # Use Stewart et al. (2020) site term with a reference Vs30 of 760 m/s

        [models.14-ModifiableGMPE]
        gmpe = "AtkinsonMacias2009"
        basin_term = "CB14BasinTerm" # Apply CB14 basin adjustment

        [models.15-ModifiableGMPE]
        gmpe = "KuehnEtAl2020SInter"
        basin_term = "M9BasinTerm" # Apply M9 basin adjustment

        [models.16-ModifiableGMPE]
        gmpe = "CampbellBozorgnia2014"
        add_delta_to_total_scalar = -0.2 # Apply an imt-constant delta to the total GMPE sigma

        [models.17-ModifiableGMPE]
        gmpe = "CampbellBozorgnia2014"
        add_delta_to_tau_scalar = -0.1 # Apply an imt-constant delta to tau

        [models.18-ModifiableGMPE]
        gmpe = "CampbellBozorgnia2014"
        add_delta_to_phi_scalar = -0.15 # Apply an imt-constant delta to phi

        [models.19-ModifiableGMPE]
        gmpe = "CampbellBozorgnia2014"
        add_delta_to_total_vector = "{'PGA': -0.1, 'SA(0.1)': -0.2, 'SA(0.5)': 0.2}" # Apply an imt-dependent delta to the total GMPE sigma

        [models.20-ModifiableGMPE]
        gmpe = "CampbellBozorgnia2014"
        add_delta_to_tau_vector = "{'PGA': -0.15, 'SA(0.1)': -0.25, 'SA(0.5)': 0.15}" # Apply an imt-dependent delta to tau

        [models.21-ModifiableGMPE]
        gmpe = "CampbellBozorgnia2014"
        add_delta_to_phi_vector = "{'PGA': 0.2, 'SA(0.1)': 0.1, 'SA(0.5)': -0.1}" # Apply an imt-dependent delta to phi

        [models.22-ModifiableGMPE]
        gmpe = "CampbellBozorgnia2014"
        set_total_sigma_as_tau_plus_delta = 0.5 # Set total sigma to square root of (tau**2 + delta**2)

        [models.23-ModifiableGMPE] # ModifiableGMPE with an underlying GSIM containing additional input arguments
        gmpe = "[AbrahamsonEtAl2014]\nregion=JPN\nusgs_basin_scaling=True" # Similar to OQ syntax for instantiating gsim from string when using openquake.hazardlib.valid.gsim
        fix_total_sigma = "{'PGA': 0.750, 'SA(0.1)': 0.800, 'SA(0.5)': 0.850}" 

        [models.24-NGAEastGMPE] # Use a gmpe table
        gmpe_table = "NGAEast_FRANKEL_J15.hdf5"
            
        [models.25-HassaniAtkinson2018] # GMPE Table GSIM
        d_sigma = 100 
        kappa0 = 0.04

        [ratios_baseline_gmm.ModifiableGMPE] # ModifiableGMPE as a Baseline GMM for attenuation curve ratio plots
        gmpe = "[AbrahamsonEtAl2014]\nregion=JPN\nusgs_basin_scaling=True"
        site_term = "BA08SiteTerm" # Arbitrary for testing execution of this capability
        
11. Using conditional GMPEs within an SMT Comparison ``.toml``. 

   Conditional GMPEs can also be specified within the SMT's Comparison module. Like within the OpenQuake Engine, these leverage ModifiableGMPE to make it possible to specify a different conditional GMPE for each intensity measure we want to compute predictions for in combination with an "underlying" GMPE.
   
   NOTE: The user should be mindful that if an intensity measure is not specified within the conditional GMPE's entry within the ``.toml`` file, then the underlying GMPE is providing the predictions for the given intensity measure. If the underlying GMPE does not support a requested intensity
   measure then it is left out of the plots for this intensity measure, as for a "regular" GMPE.

    .. code-block:: ini

        [models]

        [models.0-ModifiableGMPE] # Base GMPE and conditional GMPE both with multiple inputs
        gmpe = '[AbrahamsonEtAl2014]\nregion="JPN"\nusgs_basin_scaling=True' 
        conditional_gmpe = "{'IA': '[MacedoEtAl2019SInter]\nregion=Japan'}"

        [models.1-ModifiableGMPE] # Checking works with multiple conditional GMPEs/conditioned imts, where one of the GMPEs has no inputs
        gmpe = "AbrahamsonGulerce2020SInter"
        conditional_gmpe = "{'IA': '[MacedoEtAl2019SInter]\nregion=Japan\nrho_pga_sa1=0.52', 'PGV': 'AbrahamsonBhasin2020'}"

        [ratios_baseline_gmm.ModifiableGMPE] # This one is a bit complex: it is using the IA predicted by the MacedoEtAl2019SInter
                                             # GMPE with KuehnEtAl2020SInter as the underlying GMM, and then computing ratios against
                                             # the IA predicted by the two conditional GMPEs specified above.
        gmpe = '[KuehnEtAl2020SInter]\nregion=JPN\nsigma_mu_epsilon=1.35563'
        conditional_gmpe = "{'IA': '[MacedoEtAl2019SInter]\nregion=Japan'}"


References
==========

Abrahamson, N. A. and R. R. Youngs (1992). “A Stable Algorithm for Regression Analysis Using the Random Effects Model”. In: Bulletin of the Seismological Society of America 82(1), pages 505 – 510.

Kale, O and S. Akkar (2013). “A New Procedure for Selecting and Ranking Ground-Motion Prediction Equations (GMPES): The Euclidean Distance-Based Ranking (EDR) Method”. In: Bulletin of the Seismological Society of America 103(2A), pages 1069 – 1084.

Kotha, S. -R., G. Weatherill, and F. Cotton (2020). "A Regionally Adaptable Ground-Motion Model for Shallow Crustal Earthquakes in Europe." In: Bulletin  of Earthquake Engineering 18, pages 4091 – 4125.

Rodriguez-Marek, A., G. A. Montalva, F. Cotton, and F. Bonilla (2011). “Analysis of Single-Station Standard Deviation using the KiK-Net data”. In: Bulletin of the Seismological Society of America 101(3), pages 1242 –1258.

Sammon, J. W. (1969). "A Nonlinear Mapping for Data Structure Analysis." In: IEEE Transactions on Computers C-18 (no. 5), pages 401 - 409.

Scherbaum, F., E. Delavaud, and C. Riggelsen (2009). “Model Selection in Seismic Hazard Analysis: An Information-Theoretic Perspective”. In: Bulletin of the Seismological Society of America 99(6), pages 3234 – 3247.

Scherbaum, F., N. M., Kuehn, M. Ohrnberger and A. Koehler (2010). "Exploring the proximity of ground-motion models using high-dimensional visualization techniques." In: Earthquake Spectra 26(4), pages 1117 – 1138.

Sunny, J., M. DeAngelis, and B. Edwards (2021). "Ranking and Selection of Earthquake Ground Motion Models Using the Stochastic Area Metric." In: Seismological Research Letters 93, pages 787 – 797.

Weatherill G., S. -R. Kotha and F. Cotton. (2020). "A Regionally Adaptable  “Scaled Backbone” Ground Motion Logic Tree for Shallow Seismicity in  Europe: Application to the 2020 European Seismic Hazard Model." In: Bulletin of Earthquake Engineering 18, pages 5087 – 5117.