"""Do not invent physics steps or force the agent to keep operating on exit."""


def process(event):
    # Completion is explicit finish, official termination or the native agent's
    # final response. The operator records it; this hook never adds hold steps.
    return {}
