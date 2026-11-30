"""Summary-model response identity verification for native Pi compaction."""
import io
import json


class _VerifiedResponse:
    """Validate the actual response model before forwarding any summary bytes."""
    def __init__(self, response, stream, allowed_models):
        self.response = response
        self.lines = []
        self.payload = None
        self.model = None
        allowed = set(allowed_models)
        if stream:
            size = 0
            while self.model is None:
                line = response.readline()
                if not line:
                    raise ValueError('Summary response ended before its model identity')
                self.lines.append(line)
                size += len(line)
                if size > 16 * 1024 * 1024:
                    raise ValueError('Summary identity prefix exceeded limit')
                if not line.startswith(b'data:'):
                    continue
                data = line[5:].strip()
                if data == b'[DONE]':
                    raise ValueError('Summary response ended without model identity')
                event = json.loads(data)
                if event.get('error'):
                    raise ValueError('Summary response returned an embedded error')
                if event.get('model'):
                    self.model = event['model']
        else:
            raw = response.read()
            event = json.loads(raw)
            self.model = event.get('model')
            self.payload = io.BytesIO(raw)
        if self.model not in allowed:
            raise ValueError(f'Summary response model mismatch: {self.model!r} not in {sorted(allowed)}')
        self.lines = iter(self.lines)

    def __getattr__(self, name):
        return getattr(self.response, name)

    def readline(self, *args):
        return next(self.lines, None) or self.response.readline(*args)

    def read(self, *args):
        return self.payload.read(*args) if self.payload is not None else self.response.read(*args)
