"""Model labels for diagnostic plots; NN training does not access true T."""
NAMES = {
    "C1": ("b1","b2","b3","b4"),
    "C2": ("b1","b2","b3","b4"),
    "C3": ("b1","b2","b3","b4","b5","b6"),
    "CR3": ("alpha","lambda_loss","gamma","tau"),
    "CR4": ("lambda_loss","gamma","tau"),
    "CR5": ("lambda_loss","gamma","tau"),
}

# Keep legacy NAMES intact for existing panels; opt in to A-series by name.
A_NAMES = {
    "A1": ("a","b"), "A2": ("a","b","c"), "A3": ("a","b"),
    "A4": ("a","b","c","d"), "A5": ("a","b","c","d"),
    "A6": ("a","b","c","d"), "A7": ("a","b"),
    "A8": ("a","b","c","d"), "A9": ("b1","b2","b3","b4"),
    "A10": ("a","b","c","d"), "A11": ("alpha_u","lambda_u","gamma_u","tau_u"),
}
A_MODELS = tuple(A_NAMES)
A_LOGIT_MODELS = tuple(m + "L" for m in A_MODELS)


class _ModelNames:
    def __init__(self, model_id):
        self.parameter_names = (A_NAMES if model_id in A_NAMES else NAMES)[model_id]


# "<MODEL>L": same true parameters as <MODEL>, continuous noisy-logit response instead of a choice.
LOGIT_MODELS = tuple(m + "L" for m in NAMES)


def base_model(model_id):
    return model_id[:-1] if is_logit_model(model_id) else model_id


def is_logit_model(model_id):
    return model_id in LOGIT_MODELS + A_LOGIT_MODELS


def get_model(model_id):
    return _ModelNames(base_model(model_id))
