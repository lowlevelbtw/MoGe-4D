"""Export a bundled MoGe4D checkpoint as config.json and model.safetensors."""

import os
from pathlib import Path
from tempfile import TemporaryDirectory

import click
import torch
from safetensors.torch import save_file

from moge4d.utils.io import write_json


@click.command(help=__doc__)
@click.argument('source', type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.argument('destination', type=click.Path(file_okay=False, path_type=Path))
@click.option('--fp16', is_flag=True, help='Store floating-point tensors in FP16; reject non-finite values and conversion overflow.')
def main(source: Path, destination: Path, fp16: bool) -> None:
    filenames = ('config.json', 'model.safetensors')
    for filename in filenames:
        if (destination / filename).exists():
            raise click.ClickException(f'Destination already exists: {destination / filename}')

    checkpoint = torch.load(source, map_location='cpu', mmap=True, weights_only=True)
    if not isinstance(checkpoint, dict) or not isinstance(checkpoint.get('model_config'), dict) or not isinstance(checkpoint.get('model'), dict):
        raise click.ClickException('Expected a checkpoint containing model_config and a model state dictionary.')
    if not checkpoint['model']:
        raise click.ClickException('The model state dictionary is empty.')

    state = {}
    storages = set()
    floating_elements = 0
    max_abs = 0.0
    for name, tensor in checkpoint['model'].items():
        if not isinstance(name, str) or not isinstance(tensor, torch.Tensor) or tensor.layout != torch.strided or tensor.is_complex() or tensor.is_quantized:
            raise click.ClickException(f'Expected a named dense real tensor, got invalid state entry {name!r}.')
        if tensor.is_floating_point():
            if not torch.isfinite(tensor).all().item():
                raise click.ClickException(f'Non-finite source values in {name!r}.')
            floating_elements += tensor.numel()
            if tensor.numel():
                lower, upper = torch.aminmax(tensor)
                max_abs = max(max_abs, abs(lower.item()), abs(upper.item()))
            if fp16:
                tensor = tensor.to(torch.float16)
                if not torch.isfinite(tensor).all().item():
                    raise click.ClickException(f'FP16 overflow in {name!r}; no release files were written.')
        # Separate aliased storage only when needed by safetensors; leave the source checkpoint untouched.
        tensor = tensor.contiguous()
        storage = tensor.untyped_storage().data_ptr()
        if storage in storages:
            tensor = tensor.clone()
        storages.add(tensor.untyped_storage().data_ptr())
        state[name] = tensor

    # Stage both files before publishing, and never overwrite an existing release.
    destination.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='.checkpoint-release-', dir=destination) as staging:
        staging_dir = Path(staging)
        write_json(staging_dir / 'config.json', checkpoint['model_config'], indent=2, allow_nan=False)
        save_file(state, str(staging_dir / 'model.safetensors'), metadata={'format': 'pt'})
        published = []
        try:
            for filename in filenames:
                output = destination / filename
                os.link(staging_dir / filename, output)
                published.append(output)
        except BaseException:
            for output in published:
                output.unlink()
            raise

    size = (destination / 'model.safetensors').stat().st_size
    click.echo(f'Saved {len(state)} tensors ({floating_elements:,} floating-point elements) to {destination}.')
    click.echo(f'All source and exported floating-point values are finite; source max abs = {max_abs:.9g}.')
    click.echo(f'Weight file: {size:,} bytes; storage: {"FP16" if fp16 else "original dtypes"}.')


if __name__ == '__main__':
    main()
