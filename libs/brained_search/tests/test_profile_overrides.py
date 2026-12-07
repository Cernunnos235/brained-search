"""Tests des réglages de profils modifiables (``config.apply_profile_overrides``).

Ces surcharges sont celles que la GUI ktem écrit dans ``profiles.json`` puis
applique au démarrage et après chaque enregistrement : chaque règle protège
le moteur d'un réglage qui casserait le pipeline (deadline nulle, plafond
négatif, clé inconnue…).
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from brained_search.config import (  # noqa: E402
    PROFILES,
    apply_profile_overrides,
    resolve_profile,
)


class ApplyProfileOverridesTests(unittest.TestCase):
    def setUp(self):
        """Copie des profils : les tests ne fuient pas les uns dans les autres."""
        self._saved = {name: dict(entry) for name, entry in PROFILES.items()}
        for name, entry in PROFILES.items():
            entry["locks"] = dict(entry.get("locks") or {})

    def tearDown(self):
        PROFILES.clear()
        PROFILES.update(self._saved)

    def test_valid_override_is_applied(self):
        rejected = apply_profile_overrides(
            {"balanced": {"deadline_s": 90.0, "max_urls": 12}}
        )
        self.assertEqual(rejected, [])
        self.assertEqual(PROFILES["balanced"]["deadline_s"], 90.0)
        self.assertEqual(PROFILES["balanced"]["max_urls"], 12)

    def test_bool_and_int_are_coerced(self):
        rejected = apply_profile_overrides(
            {"extended": {"second_pass": False, "query_variants": "2"}}
        )
        self.assertEqual(rejected, [])
        self.assertIs(PROFILES["extended"]["second_pass"], False)
        self.assertEqual(PROFILES["extended"]["query_variants"], 2)

    def test_unknown_profile_and_key_are_refused(self):
        rejected = apply_profile_overrides(
            {
                "turbo": {"deadline_s": 40.0},
                "balanced": {"stage_share": {"search": 0.5}},
            }
        )
        self.assertEqual(len(rejected), 2)
        # un profil inconnu n'écrase rien, et le découpage d'étapes garde sa
        # valeur du code
        self.assertNotIn("turbo", PROFILES)
        self.assertEqual(
            PROFILES["balanced"]["stage_share"],
            {"search": 0.16, "select": 0.10, "scrape": 0.30},
        )

    def test_out_of_bounds_is_refused_and_keeps_the_previous_value(self):
        previous = PROFILES["balanced"]["max_passages"]
        rejected = apply_profile_overrides(
            {"balanced": {"deadline_s": 0.0, "max_passages": -5}}
        )
        self.assertEqual(len(rejected), 2)
        self.assertEqual(PROFILES["balanced"]["deadline_s"], 75.0)
        self.assertEqual(PROFILES["balanced"]["max_passages"], previous)

    def test_non_numeric_value_is_refused(self):
        rejected = apply_profile_overrides({"balanced": {"max_urls": "beaucoup"}})
        self.assertEqual(len(rejected), 1)
        self.assertEqual(PROFILES["balanced"]["max_urls"], 8)

    def test_overriding_a_locked_setting_releases_the_lock(self):
        # ``second_pass`` est verrouillé pour ``extended`` (toujours actif) ;
        # une valeur choisie par l'administrateur remplace le verrou du code.
        self.assertIn("second_pass", PROFILES["extended"]["locks"])
        rejected = apply_profile_overrides({"extended": {"second_pass": False}})
        self.assertEqual(rejected, [])
        self.assertNotIn("second_pass", PROFILES["extended"]["locks"])
        self.assertIs(PROFILES["extended"]["second_pass"], False)

    def test_application_is_idempotent(self):
        apply_profile_overrides({"balanced": {"deadline_s": 90.0}})
        first = dict(PROFILES["balanced"])
        rejected = apply_profile_overrides({"balanced": {"deadline_s": 90.0}})
        self.assertEqual(rejected, [])
        self.assertEqual(PROFILES["balanced"], first)

    def test_legacy_profile_names_are_accepted(self):
        rejected = apply_profile_overrides(
            {"long": {"deadline_s": 150.0}, "deep": {"max_urls": 20}}
        )
        self.assertEqual(rejected, [])
        self.assertEqual(PROFILES["extended"]["deadline_s"], 150.0)
        self.assertEqual(PROFILES["extended"]["max_urls"], 20)
        self.assertEqual(resolve_profile("long"), "extended")


if __name__ == "__main__":
    unittest.main()
