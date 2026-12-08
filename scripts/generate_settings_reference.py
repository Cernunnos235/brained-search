"""Écrit `docs/reglages-reference.md` depuis le code.

Un document de réglages écrit à la main finit toujours par dériver. Celui-ci est
rendu par :func:`brained_search.settings_reference.render_markdown` : profils,
bornes de surcharge, options de requête, fournisseurs, réglages d'exécution.
Le test `test_docs_reference_des_reglages_est_a_jour` échoue dès que le fichier
commité ne correspond plus au code.

    python scripts/generate_settings_reference.py [--check]

``--check`` n'écrit rien et sort en erreur (code 1) si le fichier est périmé :
c'est le mode utilisable en CI.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "libs" / "brained_search"))

from brained_search.settings_reference import (  # noqa: E402
    normalize_markdown,
    render_markdown,
)

TARGET = ROOT / "docs" / "reglages-reference.md"


def main(argv: list[str]) -> int:
    rendered = render_markdown()
    check = "--check" in argv
    current = TARGET.read_text(encoding="utf-8") if TARGET.is_file() else ""
    if check:
        # comparaison de contenu : prettier réaligne les tableaux du fichier
        if normalize_markdown(current) != normalize_markdown(rendered):
            print(
                f"{TARGET} n'est plus à jour : lancer "
                "`python scripts/generate_settings_reference.py`.",
                file=sys.stderr,
            )
            return 1
        print(f"{TARGET} est à jour.")
        return 0
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    TARGET.write_text(rendered, encoding="utf-8")
    print(f"{TARGET} écrit ({len(rendered.splitlines())} lignes).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
