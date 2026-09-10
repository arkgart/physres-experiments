# Pre-payload clerical amendment

At the first `prepare_data.py --split development --resolve-only` invocation, the resolver stopped in `validate_support` before any network repository-tree request, payload download, image read, feature extraction, or score computation.

The cause was a one-character transcription error in the locked copy of the already-known local `test_devices.npy` SHA-256: `...c168c54...` had omitted the `0` in the verified `...c1680c54...` sequence. The configuration was corrected to the output of `shasum -a 256` for the pinned local support file:

`e4b606dd2eec2a5f6825071eb87e656a0f7c1680c54f7d7c84ac67dbb565d9c0`

No device selection, method, endpoint, threshold, transform, or analysis rule changed.
