import unittest

from .guidance import (INVERSE_SEARCH_GUIDANCE, SEARCH_GUIDANCE_VERSION,
                       METADATA_GUIDANCE, METADATA_GUIDANCE_VERSION,
                       guidance_for_version)
from .proposal import propose_structures
from .verification import submit_candidate_verification


class GuidanceTests(unittest.TestCase):
    def test_metadata_semantics_and_missingness_are_explicit(self):
        for term in (METADATA_GUIDANCE_VERSION, "distinct model inputs", "solid powder",
                     "both matrices=unknown", "both matrices=none", "both matrices=kbr",
                     "never for sample_phase", "separately", "hidden dataset conventions"):
            self.assertIn(term, METADATA_GUIDANCE)
        for tool in (submit_candidate_verification,):
            self.assertIn("none is explicitly no medium", tool.__doc__)

    def test_search_policy_has_limits_and_evidence_boundaries(self):
        for term in (SEARCH_GUIDANCE_VERSION, "up to 40", "fixed seed 624",
                     "three generation attempts", "20 total distinct", "not server-enforced",
                     "full InChIKey", "agent-proposed", "formula/identity as unverified",
                     "two successive", "fixed candidate"):
            self.assertIn(term, INVERSE_SEARCH_GUIDANCE)

    def test_tool_descriptions_expose_controls_and_validation_limit(self):
        self.assertIn("beam_size 1–40", propose_structures.__doc__)
        self.assertIn("does NOT validate their formula", submit_candidate_verification.__doc__)

    def test_resume_can_pin_previous_search_guidance(self):
        previous = guidance_for_version("inverse-search-v2")
        current = guidance_for_version(SEARCH_GUIDANCE_VERSION)
        self.assertIn("inverse-search-v2", previous)
        self.assertNotIn("For explicitly charged formulas", previous)
        self.assertIn("For explicitly charged formulas", current)
        old_v3 = guidance_for_version("inverse-search-v3")
        self.assertNotIn('generator="final"', old_v3)
        self.assertIn('generator="best"', current)
        self.assertIn('generator="final"', current)
        self.assertIn("same training run", current)
        self.assertIn("SG(window=14, order=3)", current)
        with self.assertRaises(ValueError):
            guidance_for_version("inverse-search-unknown")


if __name__ == "__main__":
    unittest.main()
