# Add a New Backbone

Backbones are managed in `src/models/backbone_factory.py`.

## Steps

1. Add the backbone name to `SUPPORTED_BACKBONES`.
2. Ensure torchvision can build it via `torchvision.models.get_model(name, weights=...)`.
3. Add classifier-head replacement logic in `create_model`.
4. Update documentation and config defaults if needed.

## Example

If adding `resnext50_32x4d`:

1. Add to `SUPPORTED_BACKBONES`.
2. In `create_model`, route it to the ResNet branch:

```python
if backbone.startswith("resnet") or backbone.startswith("resnext"):
    model.fc = nn.Linear(model.fc.in_features, num_classes)
```

## Validation

Run:

```bash
python -m compileall src train.py test.py infer.py
```

Then run a short training sanity check:

```bash
python train.py --config configs/config.json --backbone <new_backbone> --epochs 1
```

## Common Pitfalls

- Forgetting to replace the classification layer output size.
- Using incompatible pretrained weights enum.
- Backbone name mismatch between config and torchvision API.
