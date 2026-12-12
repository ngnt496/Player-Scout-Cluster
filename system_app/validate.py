"""Validate a model handover before launching the interface."""

import argparse
import json
from pathlib import Path

from system_app.repository import DataContractError, PlayerRepository


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    args = parser.parse_args()
    try:
        repo = PlayerRepository.load(args.root)
    except (DataContractError, OSError) as exc:
        parser.exit(1, f"INVALID BUNDLE: {exc}\n")
    print(
        json.dumps(
            {
                "valid": True,
                "players": len(repo),
                "features": 29,
                "clusters": repo.cluster_count,
                "demo": repo.is_demo,
                "age_range": repo.bounds("age"),
                "overall_range": repo.bounds("overall"),
                "style_config_present": (args.root / "artifacts/style_config.json").is_file(),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
