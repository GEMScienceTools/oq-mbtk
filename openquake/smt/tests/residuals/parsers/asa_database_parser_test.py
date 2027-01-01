import os
import unittest
import numpy as np

from openquake.smt.residuals.parsers.asa_database_parser import ASADatabaseParser, ASATimeSeriesParser


BASE = os.path.join(os.path.dirname(__file__), "data")

EXP_ACCELERATION_NSAMPLES = [2456, 17880] # Nsamples of x-component per record
EXP_NRECS = 2 # Number of 3-component time histories


class ASADatabaseParserTest(unittest.TestCase):
    """
    Test that metadata is parsed correctly when using one UNAM
    record and one CICESE record.
    """
    @classmethod
    def setUpClass(cls):
        records = os.path.join(BASE, os.path.join("asa_records"))
        instance = ASADatabaseParser(db_id='1', db_name='db', input_files=records)
        cls.database = instance.parse() # Parse the metadata of each record
        del instance

    def test_metadata(self):
        self.assertEqual(len(self.database.records), EXP_NRECS)
        events = [rec.event for rec in self.database.records]
        sites = [rec.site for rec in self.database.records]
        for objs, attr, expected in [
            (events, "id", ['1989-03-10_05:19:51', '2010-04-04_22:40:40']),
            (events, "longitude", [-101.089, -115.33]),
            (events, "latitude", [17.446, 32.32]),
            (sites, "longitude", [-99.85157, -116.301]),
            (sites, "latitude", [16.84851, 32.02]),
            (sites, "instrument_type", ['DCA-333', 'GMS-18']),
            (sites, "morphology", ['ARENA - LIMO - ARCILLA  ',
                                   'Rocas graniticas no diferenciadas'])
        ]:
            self.assertEqual([getattr(obj, attr) for obj in objs], expected)
        self.assertEqual([event.magnitude.value for event in events], [4.8, 7.2])

    def test_contexts(self):
        # There is no mechanism or Vs30 in the files
        contexts = self.database.get_contexts()
        self.assertEqual(len(contexts), EXP_NRECS)
        for context, rec in zip(contexts, self.database.records):
            ctx = context["Ctx"]
            self.assertEqual((ctx.strike, ctx.dip, ctx.rake), (0., 90., 0.))
            self.assertEqual(ctx.repi[0], rec.distance.repi)
            self.assertTrue(0 < ctx.rjb[0] <= ctx.rrup[0])
            self.assertTrue(np.isnan(ctx.vs30[0]))
        with self.assertRaisesRegex(ValueError, "no file of intensity measures"):
            self.database.get_contexts(imts=["PGA"])

    def test_time_series_units(self):
        # The PGA must have the same units as the acceleration
        files = self.database.records[0].time_series_files
        for units in ["cm/s/s", "g"]:
            ts = ASATimeSeriesParser(files, units=units).parse_record()["X"]["Original"]
            self.assertEqual(ts["Units"], "cm/s/s")
            self.assertEqual(ts["PGA"], np.max(np.abs(ts["Acceleration"])))

    def test_time_series_parsing(self):
        for idx_rec, rec in enumerate(self.database.records):
            ts = ASATimeSeriesParser(rec.time_series_files).parse_record()
            self.assertEqual(EXP_ACCELERATION_NSAMPLES[idx_rec],
                             ts["X"]["Original"]["Acceleration"].shape[0])
            