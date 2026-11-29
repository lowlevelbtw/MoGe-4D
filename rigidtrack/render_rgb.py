import os
import sys
import bpy
from pathlib import Path
import random

import click
from tqdm import trange

from .utils import BlenderSilent


@click.command()
@click.option('--blend', 'blend_filepath', type=click.Path(exists=True))
@click.option('--frame-start', 'frame_start', type=int, default=None, help='Start frame index. If not specified, it will use the setting in the .blend file.')
@click.option('--frame-end', 'frame_end', type=int, default=None, help='End frame index. If not specified, it will use the setting in the .blend file.')    
@click.option('--output', 'output_path', type=click.Path(), default='./output/', help='Output directory.')
@click.option('--motion-blur', type=bool, default=None, help='Whether to enable motion blur. If not specified, it will use the setting in the .blend file.')
@click.option('--time-limit', 'time_limit', type=float, default=10.0, help='Time limit for rendering each frame in seconds.')
@click.option('--samples', 'num_samples', type=int, default=1024, help='Number of samples per pixel.')
@click.option('--verbose-render', is_flag=True, default=False, help='Whether to show render output.')
@click.option('--max-bounces', 'max_bounces', type=int, default=8, help='Maximum number of light bounces.')
@click.option('--cycles-device', 'cycles_device', type=click.Choice(['CPU', 'GPU'], case_sensitive=False), default='CPU', help='Device to use for rendering with Cycles.')
def main(blend_filepath: str, output_path: str, frame_start: int | None, frame_end: int | None, motion_blur: bool | None, time_limit: float, num_samples: int, max_bounces: int, verbose_render: bool, cycles_device: str):
    try:
        bpy.ops.wm.open_mainfile(filepath=blend_filepath)

        scene = bpy.context.scene
        output_path =  Path(output_path).absolute()
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Image settings
        scene.render.image_settings.file_format = 'JPEG'
        scene.render.image_settings.quality = 95
        if motion_blur is not None:
            scene.render.use_motion_blur = motion_blur
        
        scene.render.engine = 'CYCLES'

        # Cycles device settings
        cyc_prefs = bpy.context.preferences.addons['cycles'].preferences
        cyc_prefs.get_devices()
        if cycles_device.upper() == 'GPU' and any(d.type == 'OPTIX' for d in cyc_prefs.devices):
            # Enable OptiX if available
            for d in cyc_prefs.devices:
                d.use = (d.type == 'OPTIX')
            cyc_prefs.compute_device_type = 'OPTIX'
            scene.cycles.device = 'GPU'
            print("Using GPU with OptiX for rendering.")
        elif cycles_device.upper() == 'GPU' and any(d.type == 'CUDA' for d in cyc_prefs.devices):
            # Enable CUDA if available
            for d in cyc_prefs.devices:
                d.use = (d.type == 'CUDA')
            cyc_prefs.compute_device_type = 'CUDA'
            scene.cycles.device = 'GPU'
            print("Using GPU with CUDA for rendering.")
        else:
            # If no GPU device is found, fall back to CPU rendering
            cyc_prefs.compute_device_type = 'NONE'
            scene.cycles.device = 'CPU'
            print("Using CPU for rendering.")
                
        # Render settings
        scene.cycles.preview_samples = scene.cycles.samples = num_samples
        scene.cycles.use_denoising = True
        scene.cycles.max_bounces = max_bounces
        scene.cycles.adaptive_threshold = 0.05
        scene.cycles.use_guiding = True
        scene.cycles.guiding_training_samples = num_samples // 4
        # scene.cycles.time_limit = time_limit
        scene.render.use_persistent_data = True

        # Temporal denoising settings
        scene.cycles.use_sample_subset = True
        scene.cycles.sample_subset_length = 30
        scene.cycles.seed = random.randint(0, 1000000)
        scene.cycles.use_animated_seed = False
        
        if frame_start is not None:
            scene.frame_start = frame_start
        if frame_end is not None:
            scene.frame_end = frame_end

        base = os.path.basename(blend_filepath)
        for i_frame, frame_idx in enumerate(trange(scene.frame_start, scene.frame_end + 1, desc='Render' + base)):            
            scene.frame_set(frame_idx)
            scene.cycles.sample_subset_offset = int(scene.cycles.sample_subset_length * 0.125 * frame_idx)
            frame_output_path = Path(output_path, f'{frame_idx:04d}')
            frame_output_path.mkdir(parents=True, exist_ok=True)
            scene.render.filepath = Path(frame_output_path, 'image').as_posix()
            with BlenderSilent(silent=not verbose_render):
                bpy.ops.render.render(write_still=True)

        print("render finished!!!")
    except Exception as e:
        print(f"{e}")
        print("render failed!!!")
        raise
    finally:
        sys.stdout.flush()


if __name__ == "__main__":
    main()
