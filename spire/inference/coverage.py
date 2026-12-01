"""Image-level coverage estimation from the distribution of local SEM textures."""
import json

import numpy as np

from spire.inference.texture import LLPModel, patch_features


def describe_texture(features):
    patches = features.reshape(-1, features.shape[-1])
    quantiles = np.quantile(patches, [0.1, 0.25, 0.5, 0.75, 0.9], axis=0)
    return np.concatenate((patches.mean(axis=0), patches.std(axis=0), quantiles.ravel()))


class CoverageModel(LLPModel):
    """Estimate coverage from image labels and preserve the independent local score field."""

    def __init__(self, local_model, center, scale, weights, intercept):
        super().__init__()
        self.mu, self.sd, self.w, self.b = local_model.mu, local_model.sd, local_model.w, local_model.b
        self.center = np.asarray(center)
        self.scale = np.asarray(scale)
        self.weights = np.asarray(weights)
        self.intercept = intercept

    def predict_pct(self, img=None, prob_map=None, calibrate=True, features=None):
        if not calibrate:
            return super().predict_pct(img=img, prob_map=prob_map, calibrate=False)
        if features is None:
            if img is None:
                raise ValueError('Coverage estimation requires the SEM image or its patch features.')
            features = patch_features(img)[0]
        return float(self.predict_descriptors(describe_texture(features)))

    def predict_descriptors(self, descriptors):
        normalized = (descriptors - self.center) / self.scale
        return np.clip(normalized @ self.weights + self.intercept, 0, 100)

    @classmethod
    def load(cls, file):
        spec = json.load(file)
        if spec['version'] != 1:
            raise ValueError('Unsupported SPIRE model version.')
        local_model = LLPModel()
        for key, array in spec['local'].items():
            setattr(local_model, key, np.asarray(array) if key != 'b' else float(array))
        return cls(local_model, **spec['coverage'])

    def save(self, file):
        json.dump({
            'version': 1,
            'local': {key: np.asarray(getattr(self, key)).tolist() for key in ('mu', 'sd', 'w', 'b')},
            'coverage': {key: np.asarray(getattr(self, key)).tolist()
                         for key in ('center', 'scale', 'weights', 'intercept')},
        }, file, indent=2, allow_nan=False)
        file.write('\n')
