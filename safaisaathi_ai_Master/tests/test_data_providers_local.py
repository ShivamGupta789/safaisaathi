import json
import tempfile
import unittest
from pathlib import Path

from safaisaathi_ai.data_providers import (
    DataProvider,
    HttpProvider,
    InvalidPayloadError,
    LocalProvider,
    ProviderNotConfiguredError,
    Resource,
    ResourceNotFoundError,
)


class TestLocalProviderMockData(unittest.TestCase):
    def setUp(self):
        self.p = LocalProvider()  # defaults to data/mock/

    def test_is_a_data_provider(self):
        self.assertIsInstance(self.p, DataProvider)

    def test_every_resource_loads_and_is_non_empty(self):
        for r in Resource:
            recs = self.p.fetch(r)
            self.assertTrue(recs, r.name)
            self.assertTrue(all(isinstance(x, dict) for x in recs), r.name)

    def test_bins_and_filters(self):
        self.assertEqual(len(self.p.get_bins()), 3)
        self.assertEqual({b["bin_id"] for b in self.p.get_bins(ward_id="ward_A")}, {"bin_001", "bin_002"})
        one = self.p.get_bins(bin_id="bin_003")
        self.assertEqual(len(one), 1)
        self.assertEqual(one[0]["location"], {"lat": 20.0120, "lng": 77.0200})
        self.assertEqual(self.p.get_bins(ward_id="nope"), [])

    def test_ids_are_strings(self):
        self.assertTrue(all(isinstance(b["bin_id"], str) for b in self.p.get_bins()))

    def test_fill_history_by_bin_and_time(self):
        self.assertEqual(len(self.p.get_fill_history(bin_id="bin_001")), 3)
        mid = self.p.get_fill_history(bin_id="bin_001", start="2025-01-01T10:00:00Z", end="2025-01-01T13:00:00Z")
        self.assertEqual([r["fill_pct"] for r in mid], [48.5])
        late = self.p.get_fill_history(start="2025-01-01T18:00:00Z")
        self.assertEqual(len(late), 1)

    def test_requests_status_filter(self):
        self.assertEqual(len(self.p.get_waste_requests(status="open")), 2)
        self.assertEqual(len(self.p.get_waste_requests(status="resolved")), 1)

    def test_vehicles_facilities(self):
        self.assertEqual([v["vehicle_id"] for v in self.p.get_vehicles(status="available")], ["veh_001"])
        self.assertEqual(len(self.p.get_facilities(facility_type="landfill")), 1)

    def test_collection_sla_dumping(self):
        self.assertEqual(len(self.p.get_collection_history(bin_id="bin_001")), 2)
        self.assertEqual(len(self.p.get_collection_history(vehicle_id="veh_001")), 2)
        self.assertEqual(sum(r["breached"] for r in self.p.get_sla_history()), 1)
        self.assertEqual(len(self.p.get_dumping_events(start="2025-01-01T03:00:00Z")), 1)


class TestLocalProviderEdgeCases(unittest.TestCase):
    def _provider_with(self, filename, content):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        (Path(tmp.name) / filename).write_text(content, encoding="utf-8")
        return LocalProvider(tmp.name)

    def test_missing_file(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(ResourceNotFoundError):
                LocalProvider(d).get_bins()

    def test_bare_list_is_accepted(self):
        p = self._provider_with("bins.json", json.dumps([{"bin_id": "x1"}]))
        self.assertEqual(p.get_bins(), [{"bin_id": "x1"}])

    def test_invalid_json(self):
        p = self._provider_with("bins.json", "{not json")
        with self.assertRaises(InvalidPayloadError):
            p.get_bins()

    def test_wrong_shape(self):
        p = self._provider_with("bins.json", json.dumps({"data": "oops"}))
        with self.assertRaises(InvalidPayloadError):
            p.get_bins()


class TestHttpProviderPlaceholder(unittest.TestCase):
    def test_fetch_is_not_connected(self):
        with self.assertRaises(ProviderNotConfiguredError):
            HttpProvider(base_url="http://localhost:5000").get_bins()

    def test_url_for_builds_without_network(self):
        p = HttpProvider(base_url="http://localhost:5000/")
        self.assertEqual(p.url_for(Resource.BINS), "http://localhost:5000/api/bins")

    def test_url_for_requires_base_url(self):
        with self.assertRaises(ProviderNotConfiguredError):
            HttpProvider().url_for(Resource.BINS)


if __name__ == "__main__":
    unittest.main()
