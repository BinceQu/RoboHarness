class CallFailed(Exception):
    def __init__(self, kind, text):
        super().__init__(text)
        self.kind, self.text = kind, text

class Stop(Exception):
    pass
