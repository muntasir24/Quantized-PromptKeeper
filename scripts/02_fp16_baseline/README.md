# FP16 baseline and freezing

Runs PromptKeeper with two FP16 generations per attack query, extracts the exact frozen response text from PromptKeeper logs without stripping whitespace, serializes calibration text, and provides the mandatory FP16 MLL reconstruction gate.
