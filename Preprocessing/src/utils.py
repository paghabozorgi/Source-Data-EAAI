def get_available_devices():
    import torch

    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    return device.type


def r2_score_torch(y_true, y_pred):
    import torch

    y_true = y_true.view(-1)
    y_pred = y_pred.view(-1)
    y_mean = torch.mean(y_true)
    ss_tot = torch.sum((y_true - y_mean) ** 2)
    ss_res = torch.sum((y_true - y_pred) ** 2)
    return 1 - ss_res / (ss_tot + 1e-8)


def get_scaler(scaler_type):
    if scaler_type == "StandardScaler":
        from sklearn.preprocessing import StandardScaler
        return StandardScaler()
    if scaler_type == "MinMaxScaler":
        from sklearn.preprocessing import MinMaxScaler
        return MinMaxScaler()
    if scaler_type == "PowerTransformer":
        from sklearn.preprocessing import PowerTransformer
        return PowerTransformer()
    raise ValueError(
        f"Unknown scaler type {scaler_type!r}; choose StandardScaler, "
        "MinMaxScaler, or PowerTransformer"
    )


def format_time(seconds: float) -> str:
    seconds = int(seconds)
    days = seconds // 86400
    hours = (seconds % 86400) // 3600
    minutes = (seconds % 3600) // 60
    remainder = seconds % 60
    parts = []
    if days > 0:
        parts.append(f"{days} day{'s' if days != 1 else ''}")
    if hours > 0:
        parts.append(f"{hours} hour{'s' if hours != 1 else ''}")
    if minutes > 0:
        parts.append(f"{minutes} minute{'s' if minutes != 1 else ''}")
    if remainder > 0 or not parts:
        parts.append(f"{remainder} second{'s' if remainder != 1 else ''}")
    return ", ".join(parts)
