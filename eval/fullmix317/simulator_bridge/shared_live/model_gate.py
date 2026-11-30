"""Preload simulation without spending a model request or changing model roles."""
from common import CAMPAIGN, read


def binding_for(manifest, row=None):
    config = read(CAMPAIGN / 'model-bindings.json')
    if config.get('round_id') != manifest.get('round_id') or not config.get('enabled'):
        return None
    release = read(CAMPAIGN / 'releases' / (manifest['id'] + '.json'))
    if release.get('round_id') != manifest['round_id']:
        return None
    roles = {r.get('model_role', manifest.get('model_role')) for r in manifest.get('cases', [])}
    roles = roles or {manifest.get('model_role')}
    bindings = {}
    for role in roles:
        binding = config.get('models', {}).get(role, {})
        if (binding.get('ready') is not True or not binding.get('base_url')
                or not binding.get('model') or len(str(binding.get('checkpoint_fingerprint', ''))) != 64):
            return None
        frozen = release.get('checkpoint_fingerprints', {}).get(role)
        if frozen is None and release.get('model_role') == role:
            frozen = release.get('checkpoint_fingerprint')
        if frozen != binding['checkpoint_fingerprint']:
            return None
        bindings[role] = binding
    if row is not None:
        return bindings.get(row.get('model_role', manifest.get('model_role')))
    return bindings if len(bindings) > 1 else next(iter(bindings.values()))
