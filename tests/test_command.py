import numpy as np
import pytest

import groupnull
from groupnull.__main__ import main


@pytest.fixture
def files(tmp_path):
    """People, axis and surrogates as files; the axis has a header and a column with names."""
    rng = np.random.default_rng(0)
    axis = rng.normal(size=30)
    people = rng.normal(size=(25, 30)) + rng.normal(size=(25, 1)) * axis
    surrogates = np.array([rng.permutation(axis) for _ in range(200)])
    np.savetxt(tmp_path / "people.csv", people, delimiter=",")
    np.savetxt(tmp_path / "surrogates.csv.gz", surrogates, delimiter=",")
    (tmp_path / "axis.csv").write_text("parcel,axis\n" + "\n".join(f"area {i},{v!r}" for i, v in enumerate(axis.tolist())))
    t_map, residuals, df = groupnull.group_map(people)
    np.savetxt(tmp_path / "noise.txt", residuals.T @ residuals)
    np.save(tmp_path / "map.npy", t_map)
    (tmp_path / "maps.csv").write_text("other,mine\n" + "\n".join(f"0,{v!r}" for v in t_map.tolist()))
    return tmp_path, groupnull.corrected_test(t_map, axis, surrogates, residuals, df)


def test_people_or_map_with_covariance(files, capsys):
    folder, expected = files
    common = ["--axis", str(folder / "axis.csv"), "--surrogates", str(folder / "surrogates.csv.gz")]
    noise = ["--noise", str(folder / "noise.txt"), "--df", "24"]
    for arguments in (["--people", str(folder / "people.csv")], [str(folder / "map.npy"), *noise], [str(folder / "maps.csv"), "--column", "mine", *noise]):
        main([*arguments, *common])
        assert capsys.readouterr().out.strip() == str(expected)


def test_mistakes_are_explained(files, capsys):
    folder, _ = files
    common = ["--axis", str(folder / "axis.csv"), "--surrogates", str(folder / "surrogates.csv.gz")]
    with pytest.raises(SystemExit):
        main([str(folder / "map.npy"), *common])
    assert "--noise" in capsys.readouterr().err
    with pytest.raises(SystemExit, match="choose one by its name"):
        main([str(folder / "maps.csv"), "--noise", str(folder / "noise.txt"), *common])
    with pytest.raises(SystemExit, match="maps_and_noise"):
        main([str(folder / "map.npy"), "--noise", "abide1_reho", "--data", str(folder)])
