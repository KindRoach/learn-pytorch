import torch


class ExampleModel(torch.nn.Module):
    def __init__(
        self,
        num_layers=3,
        input_size=10,
        hidden_size=20,
        output_size=5,
        dropout=0.1,
    ):
        super(ExampleModel, self).__init__()

        self.num_layers = num_layers
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size

        self.input_layer = torch.nn.Linear(input_size, hidden_size)
        self.latent_layers = torch.nn.Sequential(
            *[
                torch.nn.Linear(hidden_size, hidden_size),
                torch.nn.ReLU(),
                torch.nn.Dropout(dropout),
            ]
            * num_layers
        )
        self.output_layer = torch.nn.Linear(hidden_size, output_size)

    def forward(self, x):
        x = self.input_layer(x)
        x = self.latent_layers(x)
        x = self.output_layer(x)
        return x


@torch.inference_mode()
def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required to run this graph capture example.")

    device = torch.device("cuda")
    model = ExampleModel(num_layers=4).to(device)
    model.eval()

    sample_input = torch.randn(1, model.input_size, device=device)

    # At least one forward pass before capturing
    _ = model(sample_input)
    torch.cuda.synchronize()

    static_x = sample_input.clone()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        static_y = model(static_x)

    print("Graph captured successfully.")

    another_input = torch.randn(1, model.input_size, device=device)
    static_x.copy_(another_input)
    g.replay()
    output_after_replay = static_y.clone()

    print("Graph Output:", output_after_replay)


if __name__ == "__main__":
    main()
