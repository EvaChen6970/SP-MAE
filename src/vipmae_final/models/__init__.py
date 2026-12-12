from .histology_proteomics import HistologyProteomicsModel


def build_model(output_channels, *, dim=256, depth=6, heads=8,
                he_feature_dim=1536, sp_feature_dim=512):
    return HistologyProteomicsModel(
        output_channels,
        dim,
        depth,
        heads,
        he_feature_dim=he_feature_dim,
        sp_feature_dim=sp_feature_dim,
    )
