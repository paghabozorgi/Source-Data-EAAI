"""Compatibility entry point for the file-driven CFAST parameter sampler."""

from scenario_parameter_sampler import *  # noqa: F401,F403
from scenario_parameter_sampler import main as _main


if __name__ == "__main__":
    _main()
