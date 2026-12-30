import torch
import torch.nn as nn


class RegressionModel(nn.Sequential):
    def __init__(self, model_details):
        self.model_details = model_details
        layers = []
        for layer in model_details["layers"]:
            layer_type = layer["type"].lower()
            if layer_type == "linear":
                layers.append(nn.Linear(layer["in_features"], layer["out_features"]))
            elif layer_type == "relu":
                layers.append(nn.ReLU())
            elif layer_type == "leakyrelu":
                layers.append(nn.LeakyReLU(
                    negative_slope=float(layer.get("negative_slope", 0.01))
                ))
        super().__init__(*layers)
        self.model_name = model_details["model_name"]
        self.parameters_count = sum(p.numel() for p in self.parameters() if p.requires_grad)
        self.preprocessing_metadata = None

    def describe(self):
        print(f"\nModel name: {self.model_name}")
        print("=" * 60)
        print(f"{'Layer':<25} {'Input -> Output':<25} {'Params':>8}")
        print("-" * 60)
        for index, layer in enumerate(self):
            if isinstance(layer, nn.Linear):
                layer_name = "Linear"
                dimensions = f"{layer.in_features} -> {layer.out_features}"
                parameters = layer.in_features * layer.out_features + layer.out_features
            elif isinstance(layer, nn.LeakyReLU):
                layer_name = f"LeakyReLU (slope={layer.negative_slope:g})"
                dimensions = ""
                parameters = 0
            else:
                layer_name = layer.__class__.__name__
                dimensions = ""
                parameters = 0
            print(f"{index + 1:<2} {layer_name:<22} {dimensions:<25} {parameters:>8,}")
        print("-" * 60)
        print(f"{'Total trainable parameters:':<50}{self.parameters_count:,}")
        print("=" * 60)

    def reset_weights(self):
        for layer in self.children():
            if hasattr(layer, "reset_parameters"):
                layer.reset_parameters()

    def save(self, path, batch_size, history=None, optimizer=None):
        checkpoint = {
            "model_state_dict": self.state_dict(),
            "model_details": self.model_details,
            "optim_state_dict": optimizer.state_dict() if optimizer else None,
            "history": history,
            "hyperparameters": {
                "learning_rate": optimizer.param_groups[0]["lr"] if optimizer else None,
                "batch_size": batch_size,
            },
            "preprocessing_metadata": self.preprocessing_metadata,
        }
        torch.save(checkpoint, path)

    @classmethod
    def load(cls, path, device="cpu"):
        checkpoint = torch.load(path, map_location=device, weights_only=False)
        model = cls(checkpoint["model_details"])
        model.load_state_dict(checkpoint["model_state_dict"])
        model.preprocessing_metadata = checkpoint.get("preprocessing_metadata")
        model.to(device)
        return model
