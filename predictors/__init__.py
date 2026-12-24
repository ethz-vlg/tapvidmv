"""Predictor registry for TAPVid-MV."""

from pathlib import Path

from tapvidmv.predictors.base import TapVidMvPredictor


def build_predictor(name: str, *, cache_root: Path | None = None) -> TapVidMvPredictor:
    """Instantiate the strict predictor registered under ``name``."""
    if name.startswith("reconstruction__"):
        parts = name.split("__")
        assert len(parts) in (2, 3)
        assert cache_root is not None
        reconstruction_source = "gt" if len(parts) == 2 else parts[2]
        if parts[1] == "st4rtrack":
            from tapvidmv.tapvidmv_baselines.st4rtrack.wrapper import St4RTrackReconstructionPredictor
            return St4RTrackReconstructionPredictor(reconstruction_source, cache_root)
        if parts[1] == "lapa":
            from tapvidmv.tapvidmv_baselines.lapa.wrapper import LapaReconstructionPredictor
            return LapaReconstructionPredictor(reconstruction_source, cache_root)

        from tapvidmv.predictors.reconstruction_conditioned import ReconstructionConditionedPredictor

        if parts[1] == "mvtap_multiview_query":
            from tapvidmv.tapvidmv_baselines.mvtap.wrapper import MvTapMultiviewQueryPredictor
            return MvTapMultiviewQueryPredictor(reconstruction_source, cache_root)
        if parts[1] == "mvtap_oracle_multitimestep_query":
            from tapvidmv.tapvidmv_baselines.mvtap.wrapper import MvTapOracleMultitimestepQueryPredictor
            return MvTapOracleMultitimestepQueryPredictor(reconstruction_source, cache_root)
        if parts[1] == "mvtap_oracle_multiview_query":
            from tapvidmv.tapvidmv_baselines.mvtap.wrapper import MvTapOracleMultiviewQueryPredictor
            return MvTapOracleMultiviewQueryPredictor(reconstruction_source, cache_root)
        if parts[1] == "mvtap_oracle_multitimestep_query_no_depth":
            from tapvidmv.tapvidmv_baselines.mvtap.wrapper import MvTapOracleMultitimestepQueryNoDepthPredictor
            return MvTapOracleMultitimestepQueryNoDepthPredictor(reconstruction_source, cache_root)
        if parts[1] == "mvtap_oracle_multiview_query_no_depth":
            from tapvidmv.tapvidmv_baselines.mvtap.wrapper import MvTapOracleMultiviewQueryNoDepthPredictor
            return MvTapOracleMultiviewQueryNoDepthPredictor(reconstruction_source, cache_root)
        return ReconstructionConditionedPredictor(parts[1], reconstruction_source, cache_root)

    if name == "static_query":
        from tapvidmv.predictors.static_query import StaticQueryDepthPredictor
        return StaticQueryDepthPredictor()
    if name == "static_query_oracle":
        from tapvidmv.predictors.static_query import StaticQueryOraclePredictor
        return StaticQueryOraclePredictor()
    if name == "spatialtrackerv2":
        from tapvidmv.tapvidmv_baselines.spatialtrackerv2.wrapper import SpatialTrackerV2Predictor
        return SpatialTrackerV2Predictor()
    if name == "st4rtrack":
        from tapvidmv.tapvidmv_baselines.st4rtrack.wrapper import St4RTrackPredictor
        return St4RTrackPredictor()
    if name == "vdpm":
        from tapvidmv.tapvidmv_baselines.vdpm.wrapper import VdpmPredictor
        return VdpmPredictor()
    if name == "any4d":
        from tapvidmv.tapvidmv_baselines.any4d.wrapper import Any4DPredictor
        return Any4DPredictor()
    if name == "l4p":
        from tapvidmv.tapvidmv_baselines.l4p.wrapper import L4PPredictor
        return L4PPredictor()
    if name == "omnix":
        from tapvidmv.tapvidmv_baselines.omnix.wrapper import OmniXPredictor
        return OmniXPredictor()
    if name == "omnix_monocular":
        from tapvidmv.tapvidmv_baselines.omnix.wrapper import OmniXPredictor
        return OmniXPredictor(multiview=False)
    if name == "4rc":
        from tapvidmv.tapvidmv_baselines.fourrc.wrapper import FourRCPredictor
        return FourRCPredictor()

    raise AssertionError(f"Unknown predictor: {name}")
