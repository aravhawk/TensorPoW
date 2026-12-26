"""Failure behavior for damaged or misplaced learned codec weights."""

from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pytest

from tensorpow.codec.learned import LearnedCodecError, load_weights


@pytest.mark.parametrize("case", ["empty", "truncated", "single_array", "non_array_member"])
def test_invalid_weights_raise_codec_error(tmp_path: Path, case: str) -> None:
    path = tmp_path / "weights.npz"
    prior = np.array([1], dtype=np.int8)
    if case == "empty":
        path.touch()
    elif case == "truncated":
        np.savez(path, position_prior=prior)
        path.write_bytes(path.read_bytes()[:-16])
    elif case == "single_array":
        with path.open("wb") as stream:
            np.save(stream, prior)
    else:
        with ZipFile(path, "w") as archive:
            archive.writestr("position_prior.npy", b"invalid")

    with pytest.raises(LearnedCodecError):
        load_weights(path)
