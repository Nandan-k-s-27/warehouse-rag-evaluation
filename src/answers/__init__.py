"""Answers with sources, from warehouse tables and documents."""

import os

# These libraries send usage events by default. The local mode promises that nothing leaves the machine.
# It has to happen here, before any of them is imported. A value that is already set wins.
os.environ.setdefault("ORT_DISABLE_TELEMETRY", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
