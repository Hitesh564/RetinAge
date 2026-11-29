import pytest

from src.vessels.automorph_posix_launcher import canonical_checkpoint
from src.vessels.run_automorph_local import merge_macular


@pytest.mark.parametrize(
    "path, expected",
    [
        ("./Saved_model/train_on_ALL-SIX/20210630_uniform_thres40_ALL-SIX_savebest_randomseed_38/G_best_F1_epoch.pth",
         "./Saved_model/train_on_ALL-SIX/20210630_uniform_thres40_ALL-SIX_savebest_randomseed_24/G_best_F1_epoch.pth"),
        ("./ALL-AV/20210724_ALL-AV_randomseed_36/Discriminator_unet/CP_best_F1_A.pth",
         "./ALL-AV/20210724_ALL-AV_randomseed_28/Discriminator_unet/CP_best_F1_A.pth"),
        ("./experiments/wnet_All_three_1024_disc_cup/42/model_checkpoint.pth",
         "./experiments/wnet_All_three_1024_disc_cup/28/model_checkpoint.pth"),
        (r".\experiments\wnet_All_three_1024_disc_cup\30\model_checkpoint.pth",
         "./experiments/wnet_All_three_1024_disc_cup/28/model_checkpoint.pth"),
        ("some/other/weights.pth", "some/other/weights.pth"),
    ],
)  # fmt: skip
def test_every_ensemble_member_maps_to_the_first(path, expected):
    assert canonical_checkpoint(path) == expected


def test_artery_and_vein_checkpoints_stay_distinct():
    a = canonical_checkpoint("./ALL-AV/x_randomseed_30/Discriminator_unet/CP_best_F1_A.pth")
    v = canonical_checkpoint("./ALL-AV/x_randomseed_30/Discriminator_unet/CP_best_F1_V.pth")
    assert a != v


def test_merge_macular_recombines_windows_rows(tmp_path):
    """AutoMorph on Windows writes artery/vein/binary measurements as separate path-named rows."""
    import pandas as pd

    base = tmp_path / "Results" / "M3" / "Macular_centred"
    base.mkdir(parents=True)
    keys = {"Disc_height": 1.0, "Disc_width": 1.0, "Cup_height": 1.0, "Cup_width": 1.0,
            "CDR_vertical": 0.5, "CDR_horizontal": 0.5}  # fmt: skip
    whole = pd.DataFrame([
        {"Name": "a.png", **keys},
        {"Name": "macular_centred_binary_skeleton\\a.png", "Fractal_dimension": 1.4},
        {"Name": "macular_centred_artery_skeleton\\a.png", "Artery_Average_width": 80.0},
        {"Name": "macular_centred_vein_skeleton\\a.png", "Vein_Average_width": -1},
    ])  # fmt: skip
    whole.to_csv(base / "Macular_Measurement.csv", index=False)
    pd.DataFrame([{"Name": "a.png", **keys, "CRAE_Knudtson": 150.0}]).to_csv(
        base / "Macular_Zone_B_Measurement.csv", index=False
    )
    out = pd.read_csv(merge_macular(tmp_path))
    assert len(out) == 1 and out.Name[0] == "a.png"
    assert out.Fractal_dimension[0] == 1.4 and out.Artery_Average_width[0] == 80.0
    assert pd.isna(out.Vein_Average_width[0])  # -1 = not measurable
    assert out.CRAE_Knudtson_zone_b[0] == 150.0


def test_single_model_cache_hits_by_value_and_stays_bounded(tmp_path, monkeypatch):
    """Regression: the artery/vein main net gets re-derived tensors (same values, new storage);
    an address-keyed, 256-entry cache never hit and filled RAM until Windows killed the process."""
    torch = pytest.importorskip("torch")
    from src.vessels import automorph_posix_launcher as L

    saved = (torch.load, torch.nn.Module.load_state_dict, torch.nn.Module.__call__)
    try:
        L.install_single_model()
        ckpt = tmp_path / "ALL-AV" / "randomseed_28" / "net.pth"
        ckpt.parent.mkdir(parents=True)
        net = torch.nn.Linear(4, 2)
        torch.save(net.state_dict(), ckpt)
        calls = {"n": 0}
        net.register_forward_hook(lambda *a: calls.__setitem__("n", calls["n"] + 1))
        net.load_state_dict(torch.load(str(ckpt)))

        x = torch.randn(3, 4)
        a = net(x)
        b = net(x.clone())  # same values, different storage -> cache hit
        assert calls["n"] == 1 and torch.equal(a, b)

        for _ in range(3 * L.CACHE_SIZE):
            net(torch.randn(3, 4))
        assert calls["n"] == 1 + 3 * L.CACHE_SIZE
        # the oldest entry was evicted, so the first input is computed again
        net(x)
        assert calls["n"] == 2 + 3 * L.CACHE_SIZE
    finally:
        torch.load, torch.nn.Module.load_state_dict, torch.nn.Module.__call__ = saved


def test_disc_script_splits_at_exactly_one_call():
    from src.common import PROJECT_ROOT
    from src.vessels.automorph_posix_launcher import DISC_CENTRE_CALL

    script = PROJECT_ROOT / "third_party/AutoMorph/M2_lwnet_disc_cup/generate_av_results.py"
    if not script.exists():
        pytest.skip("AutoMorph not cloned")
    src = script.read_text(encoding="utf-8")
    assert src.count(DISC_CENTRE_CALL) == 1
    assert "def optic_disc_centre(" in src
